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
5. Visualize results
"""

# ========================
# IMPORT LIBRARIES
# ========================
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# ========================
# MAIN FUNCTION
# ========================
def main():
    # 1. Load Dataset
    df = pd.read_csv("../data/iris.csv")  # Relative path for portability
    print("Dataset Loaded Successfully!\n")
    print("First 5 rows of the dataset:")
    print(df.head(), "\n")

    # 2. Visualize Dataset
    print("Generating pairplot for feature relationships...")
    sns.pairplot(df, hue='species')
    plt.show()

    # 3. Split Features and Labels
    X = df.drop('species', axis=1)
    y = df['species']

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

    # 9. Confusion Matrix Visualization
    cm = confusion_matrix(y_test, y_pred, labels=y.unique())
    sns.heatmap(cm, annot=True, fmt='d',
                xticklabels=y.unique(),
                yticklabels=y.unique(),
                cmap='Blues')
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()


# ========================
# ENTRY POINT
# ========================
if __name__ == "__main__":
    main()
