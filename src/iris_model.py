"""
Iris Flower Classification
--------------------------
This script trains a Logistic Regression model to classify Iris flowers into
three species: Setosa, Versicolor, and Virginica.

Steps:
1. Load and explore the dataset
2. Preprocess the data (split & scale)
3. Train the model
4. Evaluate model performance
5. Visualize results (saved to outputs/ and shown if a GUI backend is available)
"""

# ========================
# IMPORT LIBRARIES
# ========================
import os

import pandas as pd
import seaborn as sns
import matplotlib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Paths anchored to the project root so the script runs from anywhere
# (repo root or src/), not just from inside src/.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "iris.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")


def _is_interactive_backend():
    return matplotlib.get_backend().lower() not in {"agg", "pdf", "ps", "svg", "template"}


# ========================
# MAIN FUNCTION
# ========================
def main(show=True):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Load Dataset
    df = pd.read_csv(DATA_PATH)
    print("Dataset Loaded Successfully!\n")
    print("First 5 rows of the dataset:")
    print(df.head(), "\n")

    # 2. Visualize Dataset (saved to outputs/pairplot.png)
    print("Generating pairplot for feature relationships...")
    pair = sns.pairplot(df, hue="species")
    pairplot_path = os.path.join(OUTPUT_DIR, "pairplot.png")
    pair.savefig(pairplot_path)
    print(f"Saved: {pairplot_path}")

    # 3. Split Features and Labels
    X = df.drop("species", axis=1)
    y = df["species"]

    # 4. Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 5. Feature Scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # 6. Train Logistic Regression Model
    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)

    # 7. Predictions
    y_pred = model.predict(X_test)

    # 8. Evaluation Metrics
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy * 100:.2f}%\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    # 9. Confusion Matrix Visualization (saved to outputs/confusion_matrix.png)
    cm = confusion_matrix(y_test, y_pred, labels=y.unique())
    plt.figure()
    sns.heatmap(
        cm, annot=True, fmt="d",
        xticklabels=y.unique(), yticklabels=y.unique(), cmap="Blues",
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, bbox_inches="tight")
    print(f"Saved: {cm_path}")

    # Only pop up windows when a GUI backend is active (avoids blocking/headless
    # crashes when run in CI or via a non-interactive backend).
    if show and _is_interactive_backend():
        plt.show()

    return accuracy


# ========================
# ENTRY POINT
# ========================
if __name__ == "__main__":
    main()
