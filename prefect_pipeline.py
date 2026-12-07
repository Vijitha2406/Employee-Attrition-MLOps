
import pandas as pd
from prefect import task, flow

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


@task
def load_data():
    print("STEP 1: Loading Dataset")
    df = pd.read_csv("set2_employee_attrition.csv")
    print("Dataset Shape:", df.shape)
    return df


@task
def preprocess_data(df):
    print("STEP 2: Preprocessing Data")

    X = df.drop("attrition", axis=1)
    y = df["attrition"]

    num_cols = X.select_dtypes(include=["int64", "float64"]).columns
    cat_cols = X.select_dtypes(include=["object"]).columns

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

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train = preprocessor.fit_transform(X_train)
    X_test = preprocessor.transform(X_test)

    print("Preprocessing Completed")
    return X_train, X_test, y_train, y_test


@task
def train_model(X_train, y_train):
    print("STEP 3: Training Model")

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)
    print("Model Training Completed")
    return model


@task
def evaluate_model(model, X_test, y_test):
    print("STEP 4: Evaluating Model")

    predictions = model.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, predictions))
    print("Precision:", precision_score(
        y_test, predictions, pos_label="yes", zero_division=0
    ))
    print("Recall:", recall_score(
        y_test, predictions, pos_label="yes", zero_division=0
    ))
    print("F1 Score:", f1_score(
        y_test, predictions, pos_label="yes", zero_division=0
    ))

    print("Pipeline Completed Successfully!")


@flow(name="Employee Attrition MLOps Pipeline")
def employee_attrition_pipeline():
    df = load_data()
    X_train, X_test, y_train, y_test = preprocess_data(df)
    model = train_model(X_train, y_train)
    evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    employee_attrition_pipeline()
