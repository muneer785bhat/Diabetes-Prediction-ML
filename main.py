
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Import ML libraries

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# Column names
columns = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome"
]

# Load original dataset
df = pd.read_csv(
    "pima-indians-diabetes.csv",
    header=None,
    names=columns
)

print("Original Dataset Shape:", df.shape)

# Check original target distribution
print("\nOriginal Outcome Distribution:")
print(df["Outcome"].value_counts())

# Replace suspicious zeros
zero_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

df[zero_columns] = df[zero_columns].replace(0, np.nan)

# Find columns with missing values
missing_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]
# Replace suspicious zeros with NaN
df[zero_columns] = df[zero_columns].replace(0, np.nan)

print("\nMissing values:")
print(df.isnull().sum())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check remaining zeros
print("\nRemaining Zero Values:")
print((df == 0).sum())

# Check target again
print("\nFinal Outcome Distribution:")
print(df["Outcome"].value_counts())



# Histogram of glucose values

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="Glucose",
    bins=20,
    kde=True
)

plt.title("Distribution of Glucose Levels")
plt.xlabel("Glucose")
plt.ylabel("Frequency")

plt.show()



plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="Outcome"
)

plt.title("Diabetes Outcome Distribution")
plt.xlabel("Outcome (0 = Negative, 1 = Positive)")
plt.ylabel("Number of Records")

plt.show()


plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Outcome",
    y="Glucose"
)

plt.title("Glucose Levels by Diabetes Outcome")
plt.xlabel("Outcome")
plt.ylabel("Glucose Level")

plt.show()



plt.figure(figsize=(12, 8))

correlation = df.corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Diabetes Dataset Correlation Heatmap")

plt.show()



plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="Age",
    y="BMI",
    hue="Outcome"
)

plt.title("Age vs BMI by Diabetes Outcome")
plt.xlabel("Age")
plt.ylabel("BMI")

plt.show()




# Separate features and target

# Separate features and target

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Split dataset

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Features:", X_train.shape)
print("Testing Features:", X_test.shape)


print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)


# Model 1: Logistic Regression
logistic_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

# Model 2: Decision Tree
decision_tree = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ))
])

# Model 3: Random Forest
random_forest = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

# Store all models in a dictionary
models = {
    "Logistic Regression": logistic_model,
    "Decision Tree": decision_tree,
    "Random Forest": random_forest
}

# Train and evaluate all models
for name, model in models.items():

    print("\n" + "=" * 45)
    print(name)
    print("=" * 45)

    # Train
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    # Evaluation
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall:", recall_score(y_test, y_pred))
    print("F1 Score:", f1_score(y_test, y_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    
    
    # Store evaluation results
results = []

# Store confusion matrices
confusion_matrices = {}

for name, model in models.items():

    print("\n", "=" * 40)
    print(name)
    print("=" * 40)

    # Train model
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    # Store results
    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    confusion_matrices[name] = confusion_matrix(
        y_test, y_pred
    )

# Convert results into DataFrame
results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(results_df)


plt.figure(figsize=(9, 5))

sns.barplot(
    data=results_df,
    x="Model",
    y="Accuracy"
)

plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.xlabel("Machine Learning Models")
plt.ylim(0, 1)

plt.xticks(rotation=15)
plt.show()

for name, cm in confusion_matrices.items():

    plt.figure(figsize=(6, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"]
    )

    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.show()
    metrics = ["Precision", "Recall", "F1 Score"]

results_melted = results_df.melt(
    id_vars="Model",
    value_vars=metrics,
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(10, 5))

sns.barplot(
    data=results_melted,
    x="Model",
    y="Score",
    hue="Metric"
)

plt.title("Model Performance Metrics Comparison")
plt.ylim(0, 1)
plt.xticks(rotation=15)

plt.show()


for name, model in models.items():
    model.fit(X_train, y_train)
    # Evaluation code...
    
    
    # Save Random Forest model

joblib.dump(
    models["Random Forest"],
    "random_forest_diabetes_model.pkl"
)

print("\nRandom Forest model saved successfully!")


