# Iris Flower Classification 🌸

Classifies Iris flowers into their species (*Setosa*, *Versicolor*, *Virginica*)
using a Logistic Regression model trained on the classic Iris dataset.

---

## Project Overview
- **Dataset:** [Iris Dataset](https://www.kaggle.com/datasets/uciml/iris) (bundled as `data/iris.csv`, 150 rows)
- **Goal:** Predict flower species from sepal and petal measurements.
- **Algorithm:** Logistic Regression (scikit-learn, with `StandardScaler`)
- **Outputs:** A feature pairplot and a confusion matrix, saved to `outputs/`.

---

## Features
- End-to-end pipeline: load → visualize → split → scale → train → evaluate.
- Path-independent script (runs from the repo root **or** from `src/`).
- Headless-friendly: figures are saved to `outputs/` and only displayed when an
  interactive matplotlib backend is available (safe for servers/CI).
- Automated tests (`pytest`) and GitHub Actions CI.

---

## Project Structure
```
iris-flower-classification/
├── data/
│   └── iris.csv                 # bundled dataset
├── src/
│   └── iris_model.py            # training + evaluation + plots
├── tests/
│   └── test_iris_model.py       # pytest suite
├── outputs/                     # generated figures (gitignored)
├── .github/workflows/ci.yml     # CI: install + tests
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Installation
Requires Python 3.9+.

```bash
git clone https://github.com/Alshifa-siddiqui/iris-flower-classification.git
cd iris-flower-classification
python -m venv venv
# Windows: venv\Scripts\activate     |  macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

### Dependencies
`pandas`, `seaborn`, `matplotlib`, `scikit-learn` (see `requirements.txt`).

---

## Usage
```bash
python src/iris_model.py
```
Prints the accuracy and a per-class classification report, and writes
`outputs/pairplot.png` and `outputs/confusion_matrix.png`. The script works
regardless of the directory you run it from.

---

## Testing
```bash
pip install pytest
pytest tests/ -v
```
The suite (run headlessly via the `Agg` backend) verifies the dataset is
present, the model meets an accuracy threshold, and the figures are produced.

---

## Results
The Logistic Regression model achieves **100% accuracy** on the held-out test
split (`test_size=0.2`, `random_state=42`); accuracy on other random splits is
typically ~95–100%. Generated artifacts:

- `outputs/pairplot.png` — pairwise feature relationships by species.
- `outputs/confusion_matrix.png` — predicted vs. actual labels.

---

## Deployment
This is a self-contained training/evaluation script rather than a long-running
service. To run it reproducibly in a container:

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["python", "src/iris_model.py"]
```

---

## Troubleshooting
| Symptom | Cause | Fix |
|---|---|---|
| `FileNotFoundError: .../data/iris.csv` | Running an old copy of the script with a hard-coded relative path | Use the current `src/iris_model.py` (paths are anchored to the repo root). |
| A plot window blocks execution | Interactive matplotlib backend | Set `MPLBACKEND=Agg`, or rely on the saved `outputs/*.png`. |

---

## License
Released under the [MIT License](LICENSE).
