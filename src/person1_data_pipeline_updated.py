# PERSON 1
"""

This file provides:
1. Synthetic dataset generation
2. Reproducible train-test splitting
3. Unified SVM training pipeline
4. Evaluation metrics
5. Dataset plots
6. Decision boundary plots
7. Accuracy comparison plots

"""

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs, make_circles
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# 1. Global Settings
# ============================================================

RANDOM_STATE = 42
TEST_SIZE = 0.30


# ============================================================
# 2. Data Generation
# ============================================================

def generate_linear_separable_data(n_samples=300, random_state=RANDOM_STATE):
    """
    Generate a linearly separable binary classification dataset.

    This dataset represents an ideal classification case where
    a linear SVM should perform well.
    """
    X, y = make_blobs(
        n_samples=n_samples,
        centers=2,
        cluster_std=0.75,
        random_state=random_state
    )

    # Convert labels from {0, 1} to {-1, 1}
    y = np.where(y == 0, -1, 1)

    return X, y

import numpy as np

import numpy as np

import numpy as np

def generate_c_sensitive_dataset(n_samples=600, random_state=42):
    np.random.seed(random_state)

    # ---------------------------
    # 1. Base overlapping clusters
    # ---------------------------
    n1 = n_samples // 2
    n2 = n_samples - n1

    X1 = np.random.multivariate_normal(
        mean=[-1.5, 0],
        cov=[[1.8, 1.2], [1.2, 1.8]],
        size=n1
    )

    X2 = np.random.multivariate_normal(
        mean=[1.5, 0],
        cov=[[1.8, -1.0], [-1.0, 1.8]],
        size=n2
    )

    X = np.vstack([X1, X2])
    y = np.hstack([-np.ones(n1), np.ones(n2)])

    # ---------------------------
    # 2. Add boundary ambiguity noise
    # ---------------------------
    # compute distance from center (0,0)
    dist = np.linalg.norm(X, axis=1)

    # select points near decision boundary
    threshold_low = np.percentile(dist, 40)
    threshold_high = np.percentile(dist, 70)

    boundary_region = np.where(
        (dist > threshold_low) & (dist < threshold_high)
    )[0]

    # flip some labels in boundary region (key improvement)
    n_noise = int(0.25 * len(boundary_region))
    noise_idx = np.random.choice(boundary_region, n_noise, replace=False)

    y[noise_idx] *= -1

    # ---------------------------
    # 3. Add small feature noise everywhere
    # ---------------------------
    X += np.random.normal(0, 0.15, X.shape)

    return X, y

def generate_nonlinear_data(n_samples=300, noise=0.10, random_state=RANDOM_STATE):
    """
    Generate a nonlinear circular dataset.

    This dataset cannot be separated well by a straight line,
    so it is useful for testing kernel SVM models.
    """
    X, y = make_circles(
        n_samples=n_samples,
        factor=0.45,
        noise=noise,
        random_state=random_state
    )

    y = np.where(y == 0, -1, 1)

    return X, y


def get_all_datasets(random_state=RANDOM_STATE):
    """
    Return all datasets used in the experiment.
    """
    datasets = {
        "Linear Separable": generate_linear_separable_data(random_state=random_state),
        "Noisy Linear Separable": generate_c_sensitive_dataset(random_state=random_state),
        "Nonlinear Circles": generate_nonlinear_data(random_state=random_state)
    }

    return datasets


# ============================================================
# 3. Train-Test Splitting
# ============================================================

def split_data(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """
    Split the dataset into training and testing sets.

    Stratification keeps the class distribution similar in both sets.
    """
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )


# ============================================================
# 4. Unified SVM Training Pipeline
# ============================================================

def train_svm(
    X_train,
    y_train,
    kernel="linear",
    C=1.0,
    gamma="scale",
    degree=3
):
    """
    Train an SVM model using a unified pipeline.

    Parameters:
    - kernel: 'linear', 'rbf', or 'poly'
    - C: regularization parameter
    - gamma: kernel coefficient for RBF/poly kernels
    - degree: degree for polynomial kernel
    """
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel=kernel,
            C=C,
            gamma=gamma,
            degree=degree
        ))
    ])

    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time

    return model, training_time


# ============================================================
# 5. Evaluation Metrics
# ============================================================

def evaluate_model(model, X_test, y_test):
    """
    Evaluate a trained SVM model on the test set.
    """
    y_pred = model.predict(X_test)

    results = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, pos_label=1, zero_division=0),
        "recall": recall_score(y_test, y_pred, pos_label=1, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(y_test, y_pred, zero_division=0)
    }

    return results


# ============================================================
# 6. Visualization Functions
# ============================================================

def plot_dataset(X, y, title, save_path=None):
    """
    Plot a 2D dataset.
    """
    plt.figure(figsize=(6, 5))
    plt.scatter(X[:, 0], X[:, 1], c=y, edgecolor="k")
    plt.title(title)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()


def plot_decision_boundary(model, X, y, title, save_path=None):
    """
    Plot the decision boundary of a trained SVM model.
    """
    x_min, x_max = X[:, 0].min() - 1.0, X[:, 0].max() + 1.0
    y_min, y_max = X[:, 1].min() - 1.0, X[:, 1].max() + 1.0

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 400),
        np.linspace(y_min, y_max, 400)
    )

    grid = np.c_[xx.ravel(), yy.ravel()]
    Z = model.predict(grid)
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(6, 5))
    plt.contourf(xx, yy, Z, alpha=0.25)
    plt.scatter(X[:, 0], X[:, 1], c=y, edgecolor="k")
    plt.title(title)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()


def plot_accuracy_comparison(results_df, save_path=None):
    """
    Plot accuracy comparison across datasets, kernels, and C values.
    """
    labels = (
        results_df["Dataset"] + "\n" +
        results_df["Kernel"] + ", C=" +
        results_df["C"].astype(str)
    )

    plt.figure(figsize=(12, 6))
    plt.bar(labels, results_df["Accuracy"])
    plt.ylim(0, 1.05)
    plt.ylabel("Test Accuracy")
    plt.title("SVM Accuracy Comparison")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()


# ============================================================
# 7. Full Experiment Runner
# ============================================================

def run_experiment_on_dataset(
    dataset_name,
    X,
    y,
    kernels=("linear", "rbf", "poly"),
    C_values=(0.1, 1, 10),
    random_state=RANDOM_STATE
):
    """
    Run SVM experiments on one dataset using multiple kernels and C values.
    """
    X_train, X_test, y_train, y_test = split_data(
        X,
        y,
        random_state=random_state
    )

    results = []
    trained_models = {}

    for kernel in kernels:
        for C in C_values:
            model, training_time = train_svm(
                X_train,
                y_train,
                kernel=kernel,
                C=C
            )

            metrics = evaluate_model(model, X_test, y_test)

            row = {
                "Dataset": dataset_name,
                "Kernel": kernel,
                "C": C,
                "Accuracy": metrics["accuracy"],
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "Training Time": training_time
            }

            results.append(row)
            trained_models[(dataset_name, kernel, C)] = model

    return results, trained_models


def run_all_experiments(
    kernels=("linear", "rbf", "poly"),
    C_values=(0.1, 1, 10),
    random_state=RANDOM_STATE
):
    """
    Run all experiments on all datasets.
    """
    datasets = get_all_datasets(random_state=random_state)

    all_results = []
    all_models = {}

    for dataset_name, (X, y) in datasets.items():
        results, models = run_experiment_on_dataset(
            dataset_name,
            X,
            y,
            kernels=kernels,
            C_values=C_values,
            random_state=random_state
        )

        all_results.extend(results)
        all_models.update(models)

    results_df = pd.DataFrame(all_results)

    return results_df, all_models, datasets


# ============================================================
# 8. Main Program
# ============================================================

if __name__ == "__main__":

    results_df, trained_models, datasets = run_all_experiments()

    print("\n===== SVM Experiment Results =====")
    print(results_df)

    results_df.to_csv("svm_experiment_results.csv", index=False)

    # Plot generated datasets
    for dataset_name, (X, y) in datasets.items():
        filename = dataset_name.lower().replace(" ", "_") + "_dataset.png"
        plot_dataset(
            X,
            y,
            title=f"{dataset_name} Dataset",
            save_path=filename
        )

    # Plot accuracy comparison
    plot_accuracy_comparison(
        results_df,
        save_path="svm_accuracy_comparison.png"
    )

    # Example decision boundary plots using C=1
    for dataset_name, (X, y) in datasets.items():
        for kernel in ["linear", "rbf"]:
            model = trained_models[(dataset_name, kernel, 1)]
            filename = (
                dataset_name.lower().replace(" ", "_")
                + f"_{kernel}_boundary.png"
            )

            plot_decision_boundary(
                model,
                X,
                y,
                title=f"{kernel.upper()} SVM Decision Boundary on {dataset_name}",
                save_path=filename
            )
