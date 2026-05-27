"""
DecodeLabs - Artificial Intelligence Project 2
Data Classification Using AI (KNN on Iris Dataset)
Language: Python
Batch: 2026
"""

# ── IMPORTS ──────────────────────────────────────────────────
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ══════════════════════════════════════════════════════════════
# STEP 1 — LOAD & UNDERSTAND THE DATASET
# ══════════════════════════════════════════════════════════════

def load_data():
    """
    Load the Iris dataset from scikit-learn.

    Dataset Info:
        - 150 samples, 3 classes, 4 features
        - Classes: Setosa, Versicolor, Virginica
        - Features: Sepal Length, Sepal Width,
                    Petal Length, Petal Width (all in cm)
    """
    iris = load_iris()
    X = iris.data       # Features (measurements)
    y = iris.target     # Labels  (species)
    class_names = iris.target_names
    feature_names = iris.feature_names
    return X, y, class_names, feature_names


def explore_data(X, y, class_names, feature_names):
    """Print a clean summary of the dataset."""
    print("\n" + "=" * 55)
    print("  DATASET OVERVIEW — Iris Benchmark")
    print("=" * 55)
    print(f"  Total Samples  : {X.shape[0]}")
    print(f"  Features       : {X.shape[1]}")
    print(f"  Classes        : {len(class_names)}")
    print()
    print("  Feature Names:")
    for i, name in enumerate(feature_names):
        print(f"    {i+1}. {name}")
    print()
    print("  Class Names:")
    for i, name in enumerate(class_names):
        count = (y == i).sum()
        print(f"    {i} = {name}  ({count} samples)")
    print("=" * 55)


# ══════════════════════════════════════════════════════════════
# STEP 2 — SPLIT DATA (80% Train / 20% Test)
# ══════════════════════════════════════════════════════════════

def split_data(X, y):
    """
    Split dataset into training and testing sets.

    - test_size=0.2  → 20% for testing, 80% for training
    - random_state=42 → reproducible results (same split every run)
    - stratify=y     → ensures each class is proportionally
                       represented in both train and test sets
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\n" + "=" * 55)
    print("  TRAIN / TEST SPLIT")
    print("=" * 55)
    print(f"  Total samples  : {len(X)}")
    print(f"  Training set   : {len(X_train)} samples (80%)")
    print(f"  Testing set    : {len(X_test)}  samples (20%)")
    print("=" * 55)

    return X_train, X_test, y_train, y_test


# ══════════════════════════════════════════════════════════════
# STEP 3 — FEATURE SCALING (StandardScaler)
# ══════════════════════════════════════════════════════════════

def scale_features(X_train, X_test):
    """
    Normalize features using StandardScaler.

    Why scaling matters for KNN:
        KNN measures distance between points.
        Without scaling, a feature with range 0-1000
        will dominate one with range 0-1 — causing bias.
        StandardScaler → Mean = 0, Variance = 1 for all features.

    IMPORTANT: Fit scaler on training data ONLY.
               Then transform both train and test.
               (Prevents data leakage from test set)
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)  # fit + transform
    X_test_scaled = scaler.transform(X_test)         # transform only

    print("\n  Feature scaling applied (StandardScaler)")
    print("  Train mean after scaling:", X_train_scaled.mean().round(4))
    print("  Train std  after scaling:", X_train_scaled.std().round(4))

    return X_train_scaled, X_test_scaled, scaler


# ══════════════════════════════════════════════════════════════
# STEP 4 — TRAIN THE MODEL (KNN)
# ══════════════════════════════════════════════════════════════

def train_model(X_train_scaled, y_train, k=5):
    """
    Train a K-Nearest Neighbors classifier.

    How KNN works:
        For a new data point, find the K closest training
        points using Euclidean distance. The majority class
        among those K neighbors is the prediction.

    Choosing K:
        K=1 → overfitting (too sensitive to noise)
        K=100 → underfitting (too generic)
        K=5 → good balance (the elbow point)
    """
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_scaled, y_train)

    print(f"\n  Model trained: KNeighborsClassifier(k={k})")
    print(f"  Training samples used: {len(X_train_scaled)}")

    return model


# ══════════════════════════════════════════════════════════════
# STEP 5 — EVALUATE THE MODEL
# ══════════════════════════════════════════════════════════════

def evaluate_model(model, X_test_scaled, y_test, class_names):
    """
    Test the model on unseen data and report metrics.

    Metrics explained:
        Accuracy   → % of correct predictions overall
        Precision  → of all predicted positives, how many were correct
        Recall     → of all actual positives, how many did we catch
        F1 Score   → harmonic mean of precision & recall (balanced metric)
        Confusion Matrix → table showing TP, FP, FN, TN per class
    """
    predictions = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, predictions)

    print("\n" + "=" * 55)
    print("  MODEL EVALUATION RESULTS")
    print("=" * 55)
    print(f"  Accuracy Score : {accuracy * 100:.2f}%")
    print("=" * 55)

    # Detailed per-class report
    print("\n  Classification Report:")
    print("-" * 55)
    report = classification_report(
        y_test, predictions,
        target_names=class_names
    )
    print(report)

    # Confusion matrix
    print("  Confusion Matrix:")
    print("  (Rows = Actual | Columns = Predicted)")
    print("-" * 55)
    cm = confusion_matrix(y_test, predictions)
    header = "         " + "  ".join(f"{name[:8]:>8}" for name in class_names)
    print(header)
    for i, row in enumerate(cm):
        label = f"{class_names[i][:8]:>8} |"
        values = "  ".join(f"{val:>8}" for val in row)
        print(f"  {label}  {values}")
    print("=" * 55)

    return predictions, accuracy


# ══════════════════════════════════════════════════════════════
# STEP 6 — PREDICT ON NEW / CUSTOM DATA
# ══════════════════════════════════════════════════════════════

def predict_sample(model, scaler, class_names):
    """
    Let the user input custom flower measurements
    and get a real-time classification from the model.
    """
    print("\n" + "=" * 55)
    print("  LIVE PREDICTION — Enter flower measurements")
    print("=" * 55)
    print("  Features: sepal length, sepal width,")
    print("            petal length, petal width (all in cm)")
    print()

    try:
        sl = float(input("  Sepal Length (cm): "))
        sw = float(input("  Sepal Width  (cm): "))
        pl = float(input("  Petal Length (cm): "))
        pw = float(input("  Petal Width  (cm): "))

        sample = [[sl, sw, pl, pw]]
        sample_scaled = scaler.transform(sample)
        prediction = model.predict(sample_scaled)[0]
        probabilities = model.predict_proba(sample_scaled)[0]

        print()
        print(f"  Predicted Species : {class_names[prediction].upper()}")
        print()
        print("  Confidence (neighbor votes):")
        for i, cls in enumerate(class_names):
            bar = "█" * int(probabilities[i] * 20)
            print(f"    {cls:12} | {bar:<20} {probabilities[i]*100:.1f}%")
        print("=" * 55)

    except ValueError:
        print("  Invalid input. Please enter numeric values.")


# ══════════════════════════════════════════════════════════════
# STEP 7 — COMPARE DIFFERENT K VALUES
# ══════════════════════════════════════════════════════════════

def compare_k_values(X_train_scaled, X_test_scaled, y_train, y_test):
    """
    Test K values from 1 to 15 to find the best K.
    This demonstrates the bias-variance tradeoff visually.
    """
    print("\n" + "=" * 55)
    print("  K-VALUE COMPARISON (Finding the Elbow)")
    print("=" * 55)
    print(f"  {'K':>3}  | {'Accuracy':>10}  | Bar")
    print("-" * 55)

    best_k = 1
    best_acc = 0

    for k in range(1, 16):
        m = KNeighborsClassifier(n_neighbors=k)
        m.fit(X_train_scaled, y_train)
        acc = accuracy_score(y_test, m.predict(X_test_scaled))
        bar = "█" * int(acc * 30)
        marker = " ← best" if acc > best_acc else ""
        if acc > best_acc:
            best_acc = acc
            best_k = k
        print(f"  K={k:>2}  | {acc*100:>8.2f}%  | {bar}{marker}")

    print("-" * 55)
    print(f"  Best K = {best_k}  |  Best Accuracy = {best_acc*100:.2f}%")
    print("=" * 55)
    return best_k


# ══════════════════════════════════════════════════════════════
# MAIN PROGRAM
# ══════════════════════════════════════════════════════════════

def main():
    print("\n" + "╔" + "═" * 53 + "╗")
    print("║  DecodeLabs — AI Project 2                         ║")
    print("║  Data Classification Using AI (KNN + Iris)         ║")
    print("║  Batch: 2026                                        ║")
    print("╚" + "═" * 53 + "╝")

    # ── Step 1: Load data ─────────────────────────────────────
    print("\n[Step 1] Loading dataset...")
    X, y, class_names, feature_names = load_data()
    explore_data(X, y, class_names, feature_names)

    # ── Step 2: Split data ────────────────────────────────────
    print("\n[Step 2] Splitting data...")
    X_train, X_test, y_train, y_test = split_data(X, y)

    # ── Step 3: Scale features ────────────────────────────────
    print("\n[Step 3] Scaling features...")
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    # ── Step 4: Find best K first ─────────────────────────────
    print("\n[Step 4] Finding the best K value...")
    best_k = compare_k_values(X_train_scaled, X_test_scaled, y_train, y_test)

    # ── Step 5: Train with best K ─────────────────────────────
    print(f"\n[Step 5] Training final model with K={best_k}...")
    model = train_model(X_train_scaled, y_train, k=best_k)

    # ── Step 6: Evaluate ──────────────────────────────────────
    print("\n[Step 6] Evaluating model on test set...")
    predictions, accuracy = evaluate_model(
        model, X_test_scaled, y_test, class_names
    )

    # ── Step 7: Interactive prediction ───────────────────────
    print("\n[Step 7] Try a live prediction!")
    print("  (Sample values: 5.1, 3.5, 1.4, 0.2 → should be Setosa)")
    predict_sample(model, scaler, class_names)

    # ── Done ──────────────────────────────────────────────────
    print("\n  Pipeline complete. Model trained and validated.")
    print("  DecodeLabs | AI Project 2 | Batch 2026\n")


if __name__ == "__main__":
    main()
