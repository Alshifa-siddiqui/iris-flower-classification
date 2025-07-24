# Iris Flower Classification 🌸

This project classifies Iris flowers into their species (*Setosa*, *Versicolor*, *Virginica*) using a Logistic Regression model.

---

## **Project Overview**
- **Dataset:** [Iris Dataset](https://www.kaggle.com/datasets/uciml/iris)
- **Goal:** Predict flower species based on sepal and petal measurements.
- **Algorithm Used:** Logistic Regression
- **Visualization:** Pairplot and confusion matrix

---

## **Project Structure**
```bash
iris-flower-classification/
│
├── data/
│ └── iris.csv
│
├── src/
│ └── iris_model.py
│
├── requirements.txt
└── README.md
```

---

## **How to Run**
1. Clone this repository:
   ```bash
   git clone https://github.com/your-username/iris-flower-classification.git
   cd iris-flower-classification
   ```

2. Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

3. Run the model:
    ```bash
    python src/iris_model.py
    ```

---

## **Results**
```bash
The logistic regression model achieves ~95–97% accuracy on test data.

Visualizations include:

Pairplot for feature relationships.

Confusion matrix of predictions vs. actual values.
```