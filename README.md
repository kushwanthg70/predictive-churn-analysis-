# predictive-churn-analysis-
# ============================================================
# PREDICTIVE CHURN ANALYSIS
# Customer Churn Prediction using Machine Learning
# ============================================================

# ============================================================
# 1. IMPORT REQUIRED LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from google.colab import files

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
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
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

import warnings
warnings.filterwarnings("ignore")


# ============================================================
# 2. UPLOAD DATASET
# ============================================================

print("Please upload your churn CSV dataset.")

uploaded = files.upload()

# Get uploaded filename
file_name = list(uploaded.keys())[0]

# Read CSV file
df = pd.read_csv(file_name)

print("\nDataset loaded successfully!")
print("File name:", file_name)


# ============================================================
# 3. DISPLAY BASIC INFORMATION
# ============================================================

print("\n================ FIRST 5 ROWS ================\n")
display(df.head())

print("\n================ DATASET SHAPE ================\n")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\n================ COLUMN NAMES ================\n")
print(df.columns.tolist())

print("\n================ DATA TYPES ================\n")
print(df.dtypes)

print("\n================ MISSING VALUES ================\n")
print(df.isnull().sum())


# ============================================================
# 4. REMOVE UNNECESSARY COLUMNS
# ============================================================

# CustomerID does not help the model learn customer behavior.
# Therefore, remove it if it exists.

if "customerID" in df.columns:
    df = df.drop("customerID", axis=1)

elif "CustomerID" in df.columns:
    df = df.drop("CustomerID", axis=1)


# ============================================================
# 5. CLEAN TOTALCHARGES COLUMN
# ============================================================

# Telco churn datasets often contain TotalCharges
# as text because of blank values.

if "TotalCharges" in df.columns:

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )


# ============================================================
# 6. CHECK TARGET COLUMN
# ============================================================

print("\n================ TARGET COLUMN ================\n")

if "Churn" not in df.columns:
    raise ValueError(
        "The dataset must contain a column named 'Churn'."
    )

print(df["Churn"].value_counts())


# ============================================================
# 7. CONVERT TARGET VARIABLE
# ============================================================

# Convert:
# Yes -> 1
# No  -> 0

df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

# Remove rows where target is missing
df = df.dropna(subset=["Churn"])

print("\nTarget conversion completed.")

print(df["Churn"].value_counts())


# ============================================================
# 8. SEPARATE FEATURES AND TARGET
# ============================================================

X = df.drop("Churn", axis=1)

y = df["Churn"]


print("\n================ FEATURES ================\n")
print(X.columns.tolist())

print("\n================ TARGET ================\n")
print("Target: Churn")


# ============================================================
# 9. IDENTIFY NUMERICAL AND CATEGORICAL COLUMNS
# ============================================================

numerical_features = X.select_dtypes(
    include=["int64", "float64", "int32", "float32"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()


print("\n================ NUMERICAL FEATURES ================\n")
print(numerical_features)

print("\n================ CATEGORICAL FEATURES ================\n")
print(categorical_features)


# ============================================================
# 10. TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n================ TRAIN-TEST SPLIT ================\n")

print("Training samples:", X_train.shape[0])
print("Testing samples :", X_test.shape[0])


# ============================================================
# 11. PREPROCESSING PIPELINE
# ============================================================

# Numerical data:
# 1. Fill missing values with median
# 2. MinMax Scaling

numerical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            MinMaxScaler()
        )
    ]
)


# Categorical data:
# 1. Fill missing values with most frequent value
# 2. One-Hot Encoding

categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ]
)


# Combine numerical and categorical preprocessing

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            numerical_pipeline,
            numerical_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ]
)


# ============================================================
# 12. LOGISTIC REGRESSION MODEL
# ============================================================

logistic_model = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )
    ]
)


print("\n================ TRAINING LOGISTIC REGRESSION ================\n")

logistic_model.fit(
    X_train,
    y_train
)

print("Logistic Regression training completed!")


# ============================================================
# 13. LOGISTIC REGRESSION PREDICTIONS
# ============================================================

y_pred_lr = logistic_model.predict(X_test)

y_prob_lr = logistic_model.predict_proba(
    X_test
)[:, 1]


# ============================================================
# 14. LOGISTIC REGRESSION EVALUATION
# ============================================================

accuracy_lr = accuracy_score(
    y_test,
    y_pred_lr
)

precision_lr = precision_score(
    y_test,
    y_pred_lr,
    zero_division=0
)

recall_lr = recall_score(
    y_test,
    y_pred_lr,
    zero_division=0
)

f1_lr = f1_score(
    y_test,
    y_pred_lr,
    zero_division=0
)

roc_auc_lr = roc_auc_score(
    y_test,
    y_prob_lr
)


print("\n================================================")
print("LOGISTIC REGRESSION RESULTS")
print("================================================")

print("Accuracy  :", round(accuracy_lr, 4))
print("Precision :", round(precision_lr, 4))
print("Recall    :", round(recall_lr, 4))
print("F1-Score  :", round(f1_lr, 4))
print("ROC-AUC   :", round(roc_auc_lr, 4))


# ============================================================
# 15. CLASSIFICATION REPORT
# ============================================================

print("\n================ CLASSIFICATION REPORT ================\n")

print(
    classification_report(
        y_test,
        y_pred_lr,
        target_names=["No