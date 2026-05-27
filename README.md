[README_AI_P2.md](https://github.com/user-attachments/files/28296612/README_AI_P2.md)
# 🤖 DecodeLabs — Data Classification Using AI
### Artificial Intelligence · Project 2 · Batch 2026

---

## 📌 Project Overview

This project builds a complete **supervised machine learning pipeline** using the **K-Nearest Neighbors (KNN)** algorithm to classify Iris flower species. It covers the full IPO framework: loading data, feature scaling, train-test split, model training, evaluation with a confusion matrix and F1 score, K-value tuning, and live prediction.

> **"We do not write the rules. We provide history, and the machine derives the logic."**  
> — DecodeLabs, Project 2

---

## 🎯 Project Goals

| Requirement | Status |
|---|---|
| Load and understand a dataset | ✅ Done |
| Split data into training and testing sets | ✅ Done |
| Apply a simple classification algorithm (KNN) | ✅ Done |
| Feature scaling (StandardScaler) | ✅ Done |
| Evaluate with accuracy, F1 score, confusion matrix | ✅ Done |
| Find best K value automatically | ✅ Done |
| Live prediction on custom input | ✅ Done |

---

## 🗂️ The Dataset — Iris Benchmark

| Property | Value |
|---|---|
| Total Samples | 150 (balanced) |
| Classes | 3 (Setosa, Versicolor, Virginica) |
| Features | 4 (Sepal Length, Sepal Width, Petal Length, Petal Width) |
| Samples per class | 50 each |
| Source | `sklearn.datasets.load_iris()` |

---

## 🏗️ Architecture — IPO Framework

```
┌──────────────────┐     ┌────────────────────────┐     ┌──────────────────────┐
│      INPUT       │────▶│        PROCESS         │────▶│       OUTPUT         │
│                  │     │                        │     │                      │
│  Iris Dataset    │     │  1. Train-Test Split   │     │  Accuracy Score      │
│  Feature Scaling │     │  2. StandardScaler     │     │  Classification      │
│                  │     │  3. KNN Algorithm      │     │     Report           │
│                  │     │  4. model.fit()        │     │  Confusion Matrix    │
│                  │     │  5. model.predict()    │     │  F1 Score            │
└──────────────────┘     └────────────────────────┘     └──────────────────────┘
```

---

## 📁 Project Structure

```
project-2/
│
├── data_classification.py   ← Main source code (run this)
├── README.md                ← This file
```

---

## ⚙️ How It Works — Step by Step

### Step 1 — Load Data
```python
from sklearn.datasets import load_iris
iris = load_iris()
X = iris.data      # 150 x 4 feature matrix
y = iris.target    # 150 labels (0, 1, 2)
```

### Step 2 — Train/Test Split (80/20)
```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
# Training: 120 samples | Testing: 30 samples
```
`stratify=y` ensures each class appears proportionally in both sets. `random_state=42` makes results reproducible.

### Step 3 — Feature Scaling
```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # fit on train only
X_test_scaled  = scaler.transform(X_test)        # apply to test
```
KNN uses distance — without scaling, larger-range features dominate. StandardScaler brings all features to Mean=0, Variance=1.

### Step 4 — Train the Model
```python
from sklearn.neighbors import KNeighborsClassifier
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train_scaled, y_train)
```
KNN stores the training data and classifies new points by majority vote among the K nearest neighbors.

### Step 5 — Evaluate
```python
from sklearn.metrics import accuracy_score, classification_report
predictions = model.predict(X_test_scaled)
print(accuracy_score(y_test, predictions))         # Overall accuracy
print(classification_report(y_test, predictions))  # Per-class metrics
```

---

## 🧮 Metrics Explained

| Metric | What it means |
|---|---|
| **Accuracy** | % of all predictions that were correct |
| **Precision** | Of everything the model labeled as Class X, how many actually were Class X |
| **Recall** | Of all actual Class X samples, how many did the model correctly find |
| **F1 Score** | Harmonic mean of Precision and Recall — best single metric for balanced data |
| **Confusion Matrix** | Grid showing correct and incorrect predictions per class |

### Why not just use Accuracy?

On **imbalanced data** (e.g. 990 healthy, 10 sick), a model that always predicts "healthy" gets 99% accuracy — but misses every sick patient. F1 Score catches this. The Iris dataset is balanced (50 each), so accuracy is fine here, but the principle is critical in real-world AI.

---

## 📊 KNN — Choosing K

| K Value | Problem | Result |
|---|---|---|
| K = 1 | Overfitting — memorises noise | High train, low test accuracy |
| K = 5 | Good balance — default choice | Stable, generalises well |
| K = 100 | Underfitting — too generic | Both train and test accuracy drop |

The program automatically tests K=1 to K=15 and selects the best one.

---

## 🚀 How to Run

### Prerequisites
```bash
pip install scikit-learn pandas numpy
```

### Run
```bash
python data_classification.py
```

### Sample Output
```
╔═════════════════════════════════════════════════════╗
║  DecodeLabs — AI Project 2                         ║
║  Data Classification Using AI (KNN + Iris)         ║
╚═════════════════════════════════════════════════════╝

[Step 1] Loading dataset...
  Total Samples  : 150
  Classes        : 3 (setosa, versicolor, virginica)

[Step 6] Evaluating model on test set...
  Accuracy Score : 96.67%

  Classification Report:
                precision  recall  f1-score
      setosa       1.00     1.00     1.00
  versicolor       0.91     1.00     0.95
   virginica       1.00     0.90     0.95

[Step 7] Live Prediction:
  Input  : sepal=5.1cm, 3.5cm | petal=1.4cm, 0.2cm
  Result : SETOSA (100% confidence)
```

### Live Prediction Input
When prompted, enter any flower's measurements:
```
Sepal Length (cm): 5.1
Sepal Width  (cm): 3.5
Petal Length (cm): 1.4
Petal Width  (cm): 0.2
→ Predicted: SETOSA
```

---

## 📦 Libraries Used

| Library | Purpose |
|---|---|
| `scikit-learn` | ML algorithms, dataset, metrics, scaler |
| `numpy` | Numerical operations (used internally by sklearn) |

No external data files needed — dataset is built into scikit-learn.

---

## 🔮 Possible Extensions

- Try a different algorithm: `DecisionTreeClassifier`, `RandomForestClassifier`, `SVC`
- Load a CSV dataset instead of the built-in Iris
- Add cross-validation (`cross_val_score`) for more reliable evaluation
- Save the trained model to disk with `joblib`
- Plot a confusion matrix heatmap with `matplotlib`

---

## 📬 Contact — DecodeLabs

| | |
|---|---|
| 🌐 Website | www.decodelabs.tech |
| ✉️ Email | decodelabs.tech@gmail.com |
| 📞 Phone | +91 89330 06408 |
| 📍 Location | Greater Lucknow, India |

---

*DecodeLabs Industrial Training Kit · Batch 2026 · Project 2 of AI Track*
