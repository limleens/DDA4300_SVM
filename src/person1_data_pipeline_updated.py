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

def generate_noisy_linear_dataset(n_samples=600, random_state=42):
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
    dist = np.abs(X[:, 0])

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
        "Noisy Linear Separable": generate_noisy_linear_dataset(random_state=random_state),
        "Nonlinear Circles": generate_nonlinear_data(random_state=random_state)
    }

    return datasets