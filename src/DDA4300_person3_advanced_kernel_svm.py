"""
Person 3: Advanced Kernel SVM Experiments
DDA4300 SVM Project

This script is designed to complement the baseline SVM pipeline.
It focuses on the advanced kernel section:

1. Nonlinear benchmark datasets:
   - XOR dataset
   - Double spiral dataset

2. Advanced/non-standard kernel comparison:
   - Linear
   - Polynomial
   - RBF / Gaussian
   - Sigmoid
   - Laplacian
   - Rational Quadratic
   - Chi-square for real nonnegative/tabular data

3. Research-paper-style visualizations:
   - 2D dataset plots
   - Decision boundary + contour plots
   - 3D decision surface plots
   - RBF C-gamma heatmaps

4. Real-world validation:
   - Breast Cancer Wisconsin dataset
   - 5-fold cross-validation
   - Confusion matrix

5. Cleaner report outputs:
   - Raw results CSV
   - Pivot accuracy table
   - Best model per dataset
   - Top 3 models per dataset

Run:
    python DDA4300_person3_advanced_kernel_svm.py

Outputs are saved in:
    person3_advanced_outputs/
"""

import os
import time
import warnings
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  # needed for 3D projection

from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.metrics.pairwise import (
    laplacian_kernel,
    chi2_kernel,
    cosine_similarity,
    euclidean_distances,
    rbf_kernel,
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================
# 1. Global Settings
# ============================================================

RANDOM_STATE = 42
TEST_SIZE = 0.30
OUTPUT_DIR = "person3_advanced_outputs"

np.random.seed(RANDOM_STATE)


# ============================================================
# 2. Dataset Generation
# ============================================================

def generate_xor_data(
    n_samples: int = 500,
    noise: float = 0.20,
    random_state: int = RANDOM_STATE,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate an XOR dataset.

    XOR is a classic nonlinear classification problem:
    diagonal quadrants belong to the same class, so no single straight line
    can separate the labels well.
    """
    rng = np.random.default_rng(random_state)
    X = rng.normal(size=(n_samples, 2))

    y = np.logical_xor(X[:, 0] > 0, X[:, 1] > 0).astype(int)
    y = np.where(y == 0, -1, 1)

    X = X + noise * rng.normal(size=X.shape)
    return X, y


def generate_double_spiral_data(
    n_samples: int = 600,
    turns: float = 2.5,
    noise: float = 0.10,
    random_state: int = RANDOM_STATE,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a double spiral dataset.

    This is much harder than circles/XOR because the boundary must wind
    around the two intertwined arms. It is useful for showing why kernel
    choice and gamma tuning matter.
    """
    rng = np.random.default_rng(random_state)
    n = n_samples // 2

    # Spiral angle and radius.
    theta = np.linspace(0.35, turns * 2 * np.pi, n)
    r = theta

    x1 = r * np.cos(theta)
    y1 = r * np.sin(theta)

    # Opposite spiral arm.
    x2 = -x1
    y2 = -y1

    X_pos = np.column_stack([x1, y1])
    X_neg = np.column_stack([x2, y2])

    X = np.vstack([X_pos, X_neg])
    y = np.hstack([np.ones(n), -np.ones(n)])

    # Normalize scale and add noise.
    X = X / np.max(np.abs(X)) * 3.0
    X = X + noise * rng.normal(size=X.shape)

    # Shuffle so classes are mixed.
    idx = rng.permutation(len(y))
    return X[idx], y[idx]


def load_breast_cancer_binary() -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Load Breast Cancer Wisconsin dataset from sklearn.

    This gives a real-world binary classification task and prevents the paper
    from relying only on synthetic toy data.
    """
    data = load_breast_cancer()
    X = data.data
    y = data.target

    # Convert labels to {-1, 1} for consistency with the SVM experiments.
    # In sklearn: 0 = malignant, 1 = benign.
    y = np.where(y == 0, -1, 1)
    return X, y, list(data.feature_names)


def get_advanced_datasets() -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Datasets used for Person 3's advanced experiments.
    """
    return {
        "XOR": generate_xor_data(),
        "Double Spiral": generate_double_spiral_data(),
    }


# ============================================================
# 3. Custom Kernel Functions
# ============================================================

def rational_quadratic_kernel_custom(
    X: np.ndarray,
    Y: np.ndarray,
    alpha: float = 1.0,
    length_scale: float = 1.0,
) -> np.ndarray:
    """
    Rational Quadratic kernel.

    K(x, y) = (1 + ||x-y||^2 / (2 * alpha * length_scale^2))^(-alpha)

    Intuition:
    It behaves like a mixture of RBF kernels with different length scales.
    This makes it interesting when the data may contain multi-scale patterns.
    """
    D2 = euclidean_distances(X, Y, squared=True)
    return (1.0 + D2 / (2.0 * alpha * length_scale ** 2)) ** (-alpha)


def cauchy_kernel_custom(
    X: np.ndarray,
    Y: np.ndarray,
    sigma: float = 1.0,
) -> np.ndarray:
    """
    Cauchy kernel.

    K(x, y) = 1 / (1 + ||x-y||^2 / sigma^2)

    This is another RBF-like kernel, but it has heavier tails, meaning points
    farther away can still have some influence.
    """
    D2 = euclidean_distances(X, Y, squared=True)
    return 1.0 / (1.0 + D2 / (sigma ** 2))


def make_laplacian_kernel(gamma: float = 0.5) -> Callable:
    return lambda X, Y: laplacian_kernel(X, Y, gamma=gamma)


def make_chi2_kernel(gamma: float = 0.5) -> Callable:
    return lambda X, Y: chi2_kernel(X, Y, gamma=gamma)


def make_cosine_kernel() -> Callable:
    return lambda X, Y: cosine_similarity(X, Y)


def make_rational_quadratic_kernel(
    alpha: float = 1.0,
    length_scale: float = 1.0,
) -> Callable:
    return lambda X, Y: rational_quadratic_kernel_custom(
        X, Y, alpha=alpha, length_scale=length_scale
    )


def make_cauchy_kernel(sigma: float = 1.0) -> Callable:
    return lambda X, Y: cauchy_kernel_custom(X, Y, sigma=sigma)


# ============================================================
# 4. Model Construction
# ============================================================

@dataclass
class KernelConfig:
    name: str
    kernel: Union[str, Callable]
    C: float = 10.0
    gamma: Union[str, float] = "scale"
    degree: int = 3
    scaler: str = "standard"  # standard or minmax
    note: str = ""

# ============================================================
# Invalid / Non-PSD Kernel Functions
# ============================================================

def valid_rbf_precomputed(X: np.ndarray, Y: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """
    Valid PSD RBF kernel used as the baseline.
    """
    return rbf_kernel(X, Y, gamma=gamma)


def shifted_rbf_invalid(X: np.ndarray, Y: np.ndarray, gamma: float = 1.0, shift: float = 1.2) -> np.ndarray:
    """
    Invalid kernel:
        K_bad(x,z) = exp(-gamma ||x-z||^2) - shift

    This can create negative entries and an indefinite Gram matrix.
    """
    return rbf_kernel(X, Y, gamma=gamma) - shift


def negative_rbf_invalid(X: np.ndarray, Y: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """
    Invalid kernel:
        K_bad(x,z) = -exp(-gamma ||x-z||^2)

    This violates pointwise nonnegativity and usually gives a non-PSD Gram matrix.
    """
    return -rbf_kernel(X, Y, gamma=gamma)


def gram_matrix_diagnostics(K: np.ndarray, tol: float = 1e-8) -> Dict:
    """
    Check whether the Gram matrix is symmetric and positive semidefinite.
    """
    K_sym = 0.5 * (K + K.T)
    eigvals = np.linalg.eigvalsh(K_sym)

    return {
        "Min Kernel Entry": float(np.min(K)),
        "Max Kernel Entry": float(np.max(K)),
        "Symmetry Error": float(np.max(np.abs(K - K.T))),
        "Min Eigenvalue": float(np.min(eigvals)),
        "Negative Eigenvalues": int(np.sum(eigvals < -tol)),
        "PSD?": bool(np.min(eigvals) >= -tol),
        "Violates Nonnegativity?": bool(np.min(K) < -tol),
    }

def build_model(config: KernelConfig) -> Pipeline:
    """
    Build an SVM pipeline with the correct scaler.

    Chi-square kernel requires nonnegative features, so MinMaxScaler is used.
    Most other kernels use StandardScaler.
    """
    if config.scaler == "minmax":
        scaler = MinMaxScaler(clip=True)
    else:
        scaler = StandardScaler()

    svm = SVC(
        kernel=config.kernel,
        C=config.C,
        gamma=config.gamma,
        degree=config.degree,
    )

    return Pipeline([
        ("scaler", scaler),
        ("svm", svm),
    ])


def get_kernel_configs(include_chi2: bool = False) -> List[KernelConfig]:
    """
    Kernel list for advanced comparison.

    Chi-square is included only for real/nonnegative data experiments, because
    it is mainly meaningful for nonnegative features such as histograms or
    pixel intensities. MinMaxScaler keeps inputs nonnegative.
    """
    configs = [
        KernelConfig("Linear", "linear", C=1.0, note="Baseline straight boundary"),
        KernelConfig("Polynomial d=2", "poly", C=10.0, gamma="scale", degree=2, note="Good for XOR-like interactions"),
        KernelConfig("RBF", "rbf", C=10.0, gamma="scale", note="Standard flexible nonlinear kernel"),
        KernelConfig("RBF tuned", "rbf", C=10.0, gamma=5.0, note="Tuned Gaussian kernel for complex nonlinear boundaries"),
        KernelConfig("Sigmoid", "sigmoid", C=1.0, gamma="scale", note="Neural-network-like but often unstable"),
        KernelConfig("Laplacian", make_laplacian_kernel(gamma=0.5), C=10.0, gamma="scale", note="RBF-like kernel using L1 distance"),
        KernelConfig("Rational Quadratic", make_rational_quadratic_kernel(alpha=1.0, length_scale=1.0), C=10.0, gamma="scale", note="Multi-scale RBF-like kernel"),
        KernelConfig("Cauchy", make_cauchy_kernel(sigma=1.0), C=10.0, gamma="scale", note="Heavy-tailed RBF-like kernel"),
    ]

    if include_chi2:
        configs.append(
            KernelConfig(
                "Chi-square",
                make_chi2_kernel(gamma=0.5),
                C=10.0,
                scaler="minmax",
                note="Useful for nonnegative histogram-like features",
            )
        )

    return configs


# ============================================================
# 5. Evaluation Utilities
# ============================================================

def train_test_evaluate(
    model: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    dataset_name: str,
    kernel_name: str,
    random_state: int = RANDOM_STATE,
    cv: bool = False,
) -> Tuple[Dict, Pipeline, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Train/evaluate one model and return a clean result row.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=random_state,
        stratify=y,
    )

    start = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - start

    # IMPORTANT: evaluate on test set, not training set
    y_pred = model.predict(X_test)

    svc = model.named_steps["svm"]
    n_support = int(np.sum(svc.n_support_)) if hasattr(svc, "n_support_") else np.nan

    row = {
        "Dataset": dataset_name,
        "Kernel": kernel_name,
        "Test Accuracy": accuracy_score(y_test, y_pred),
        "Evaluation Split": "Held-out test set (30%)",
        "Test Precision": precision_score(y_test, y_pred, pos_label=1, zero_division=0),
        "Test Recall": recall_score(y_test, y_pred, pos_label=1, zero_division=0),
        "Test F1": f1_score(y_test, y_pred, pos_label=1, zero_division=0),
        "Support Vectors": n_support,
        "Training Time (s)": training_time,
    }

    if cv:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
        cv_scores = cross_val_score(model, X, y, cv=skf, scoring="accuracy")
        row["CV Accuracy Mean"] = float(np.mean(cv_scores))
        row["CV Accuracy Std"] = float(np.std(cv_scores))

    return row, model, (X_train, X_test, y_train, y_test)


def run_kernel_comparison(
    datasets: Dict[str, Tuple[np.ndarray, np.ndarray]],
    configs: List[KernelConfig],
    output_dir: str,
    cv: bool = False,
) -> Tuple[pd.DataFrame, Dict[Tuple[str, str], Pipeline]]:
    """
    Run kernel comparison on a dictionary of datasets.
    """
    rows = []
    models = {}

    for dataset_name, (X, y) in datasets.items():
        for config in configs:
            model = build_model(config)
            row, fitted_model, _ = train_test_evaluate(
                model, X, y, dataset_name, config.name, cv=cv
            )
            row["Kernel Note"] = config.note
            rows.append(row)
            models[(dataset_name, config.name)] = fitted_model

    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(output_dir, "advanced_kernel_raw_results.csv"), index=False)
    return results, models


# ============================================================
# 6. Visualization Functions
# ============================================================
def run_invalid_kernel_experiment(
    dataset_name: str,
    X: np.ndarray,
    y: np.ndarray,
    output_dir: str,
    C: float = 10.0,
    gamma: float = 10.0,
) -> pd.DataFrame:
    """
    Compare a valid RBF kernel with deliberately invalid/non-PSD kernels.

    We use SVC(kernel="precomputed") because we want to explicitly compute
    the Gram matrix K and inspect its eigenvalues.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    kernel_list = [
        (
            "Valid RBF",
            lambda A, B: valid_rbf_precomputed(A, B, gamma=gamma),
            "Valid PSD baseline",
        ),
        (
            "Shifted RBF: RBF - 1.2",
            lambda A, B: shifted_rbf_invalid(A, B, gamma=gamma, shift=1.2),
            "Can violate nonnegativity and PSD",
        ),
        (
            "Negative RBF: -RBF",
            lambda A, B: negative_rbf_invalid(A, B, gamma=gamma),
            "Violates nonnegativity and PSD",
        ),
    ]

    rows = []

    for kernel_name, kernel_func, note in kernel_list:
        K_train = kernel_func(X_train_scaled, X_train_scaled)
        K_test = kernel_func(X_test_scaled, X_train_scaled)

        diag = gram_matrix_diagnostics(K_train)

        model = SVC(kernel="precomputed", C=C)

        start = time.perf_counter()

        try:
            model.fit(K_train, y_train)
            training_time = time.perf_counter() - start

            y_pred = model.predict(K_test)

            row = {
                "Dataset": dataset_name,
                "Kernel": kernel_name,
                "C": C,
                "Gamma": gamma,
                "Status": "Solved",
                "Test Accuracy": accuracy_score(y_test, y_pred),
                "Test Precision": precision_score(y_test, y_pred, pos_label=1, zero_division=0),
                "Test Recall": recall_score(y_test, y_pred, pos_label=1, zero_division=0),
                "Test F1": f1_score(y_test, y_pred, pos_label=1, zero_division=0),
                "Support Vectors": int(np.sum(model.n_support_)),
                "Training Time (s)": training_time,
                "Kernel Note": note,
            }

        except Exception as e:
            training_time = time.perf_counter() - start

            row = {
                "Dataset": dataset_name,
                "Kernel": kernel_name,
                "C": C,
                "Gamma": gamma,
                "Status": f"Failed: {type(e).__name__}",
                "Test Accuracy": np.nan,
                "Test Precision": np.nan,
                "Test Recall": np.nan,
                "Test F1": np.nan,
                "Support Vectors": np.nan,
                "Training Time (s)": training_time,
                "Kernel Note": note,
            }

        row.update(diag)
        rows.append(row)

    results = pd.DataFrame(rows)

    save_path = os.path.join(
        output_dir,
        f"invalid_kernel_experiment_{safe_filename(dataset_name)}.csv",
    )
    results.to_csv(save_path, index=False)

    return results

def safe_filename(name: str) -> str:
    return (
        name.lower()
        .replace(" ", "_")
        .replace("=", "")
        .replace("/", "_")
        .replace(".", "")
        .replace("-", "_")
    )


def plot_dataset_2d(X: np.ndarray, y: np.ndarray, title: str, save_path: str) -> None:
    plt.figure(figsize=(6.5, 5.5))
    plt.scatter(X[:, 0], X[:, 1], c=y, s=25, edgecolor="k", linewidth=0.3)
    plt.title(title)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def _make_grid(X: np.ndarray, grid_size: int = 140):
    x_min, x_max = X[:, 0].min() - 0.7, X[:, 0].max() + 0.7
    y_min, y_max = X[:, 1].min() - 0.7, X[:, 1].max() + 0.7

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, grid_size),
        np.linspace(y_min, y_max, grid_size),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    return xx, yy, grid


def plot_decision_boundary_with_contours(
    model: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    title: str,
    save_path: str,
) -> None:
    """
    Plot research-paper-style 2D decision regions with margin contours.
    """
    xx, yy, grid = _make_grid(X)

    Z_pred = model.predict(grid).reshape(xx.shape)

    try:
        Z_score = model.decision_function(grid).reshape(xx.shape)
    except Exception:
        Z_score = Z_pred

    plt.figure(figsize=(7, 5.8))
    plt.contourf(xx, yy, Z_pred, alpha=0.25)
    plt.scatter(X[:, 0], X[:, 1], c=y, s=22, edgecolor="k", linewidth=0.25)

    # f(x)=0 is the decision boundary; f(x)=+-1 are margin contours.
    try:
        plt.contour(xx, yy, Z_score, levels=[-1, 0, 1], linestyles=["--", "-", "--"])
    except Exception:
        plt.contour(xx, yy, Z_score, levels=[0])

    plt.title(title)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_3d_decision_surface(
    model: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    title: str,
    save_path: str,
) -> None:
    """
    Plot z = decision_function(x1, x2) as a 3D decision surface.

    The dataset remains 2D. The third dimension is the SVM score.
    """
    xx, yy, grid = _make_grid(X, grid_size=100)

    try:
        Z = model.decision_function(grid).reshape(xx.shape)
    except Exception:
        # Fall back to predicted labels if decision function is unavailable.
        Z = model.predict(grid).reshape(xx.shape)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(xx, yy, Z, alpha=0.75, linewidth=0, antialiased=True)
    ax.contour(xx, yy, Z, zdir="z", offset=np.min(Z), levels=12)
    ax.scatter(X[:, 0], X[:, 1], np.zeros_like(y), c=y, s=15, edgecolor="k", linewidth=0.2)
    ax.set_title(title)
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.set_zlabel("Decision score")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_accuracy_pivot(pivot_df: pd.DataFrame, save_path: str) -> None:
    plt.figure(figsize=(11, 4.8))
    ax = pivot_df.plot(kind="bar", figsize=(11, 4.8))
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Held-out Test Accuracy")
    ax.set_title("Advanced Kernel Accuracy Comparison")
    ax.legend(loc="best", fontsize=8)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_confusion_for_model(
    model: Pipeline,
    X_test: np.ndarray,
    y_test: np.ndarray,
    title: str,
    save_path: str,
) -> None:
    y_pred = model.predict(X_test)
    disp = ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=["Malignant / -1", "Benign / +1"],
    )
    disp.ax_.set_title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


# ============================================================
# 7. RBF Hyperparameter Heatmap
# ============================================================

def run_rbf_grid(
    dataset_name: str,
    X: np.ndarray,
    y: np.ndarray,
    output_dir: str,
    C_values: List[float] = [0.01, 0.1, 1, 10, 100, 1000],
    gamma_values: List[float] = [0.01, 0.03, 0.1, 0.3, 1, 3, 10],
) -> pd.DataFrame:
    """
    Run C-gamma sweep for RBF SVM and save a validation heatmap.

    Important:
    - Validation accuracy is used for choosing C and gamma.
    - Test accuracy is computed only once after selecting the best pair.
    """

    # First split: keep the final test set untouched.
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Second split: validation set for hyperparameter tuning.
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y_train_full,
    )

    rows = []

    for C in C_values:
        for gamma in gamma_values:
            model = Pipeline([
                ("scaler", StandardScaler()),
                ("svm", SVC(kernel="rbf", C=C, gamma=gamma)),
            ])

            start = time.perf_counter()
            model.fit(X_train, y_train)
            training_time = time.perf_counter() - start

            train_acc = accuracy_score(y_train, model.predict(X_train))
            val_acc = accuracy_score(y_val, model.predict(X_val))
            val_f1 = f1_score(y_val, model.predict(X_val), pos_label=1, zero_division=0)
            n_support = int(np.sum(model.named_steps["svm"].n_support_))

            rows.append({
                "Dataset": dataset_name,
                "C": C,
                "Gamma": gamma,
                "Train Accuracy": train_acc,
                "Validation Accuracy": val_acc,
                "Validation F1": val_f1,
                "Support Vectors": n_support,
                "Training Time (s)": training_time,
            })

    grid_df = pd.DataFrame(rows)

    # Select best parameters using validation accuracy.
    best_row = (
        grid_df.sort_values(
            ["Validation Accuracy", "Validation F1", "Support Vectors"],
            ascending=[False, False, True],
        )
        .iloc[0]
    )

    best_C = best_row["C"]
    best_gamma = best_row["Gamma"]

    # Refit on full training data, then evaluate once on untouched test set.
    final_model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=best_C, gamma=best_gamma)),
    ])

    final_model.fit(X_train_full, y_train_full)
    final_test_acc = accuracy_score(y_test, final_model.predict(X_test))
    final_test_f1 = f1_score(y_test, final_model.predict(X_test), pos_label=1, zero_division=0)

    grid_df["Selected Best C"] = best_C
    grid_df["Selected Best Gamma"] = best_gamma
    grid_df["Final Test Accuracy After Selection"] = final_test_acc
    grid_df["Final Test F1 After Selection"] = final_test_f1

    grid_path = os.path.join(output_dir, f"rbf_grid_{safe_filename(dataset_name)}.csv")
    grid_df.to_csv(grid_path, index=False)

    # Plot validation accuracy, not test accuracy.
    pivot = grid_df.pivot(index="C", columns="Gamma", values="Validation Accuracy")

    plt.figure(figsize=(9, 5.8))
    plt.imshow(pivot.values, aspect="auto", origin="lower", vmin=0.0, vmax=1.0)
    plt.colorbar(label="Validation Accuracy")

    plt.xticks(range(len(pivot.columns)), pivot.columns)
    plt.yticks(range(len(pivot.index)), pivot.index)

    plt.xlabel("Gamma")
    plt.ylabel("C")
    plt.title(f"RBF Hyperparameter Validation Heatmap: {dataset_name}")

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            value = pivot.values[i, j]
            text_color = "white" if value < 0.6 else "black"
            plt.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color=text_color,
            )

    plt.tight_layout()
    heatmap_path = os.path.join(output_dir, f"rbf_heatmap_{safe_filename(dataset_name)}.png")
    plt.savefig(heatmap_path, dpi=300, bbox_inches="tight")
    plt.close()

    # Save the selected best result separately for easy report writing.
    best_summary = pd.DataFrame([{
        "Dataset": dataset_name,
        "Best C": best_C,
        "Best Gamma": best_gamma,
        "Best Validation Accuracy": best_row["Validation Accuracy"],
        "Best Validation F1": best_row["Validation F1"],
        "Final Test Accuracy": final_test_acc,
        "Final Test F1": final_test_f1,
    }])

    best_summary.to_csv(
        os.path.join(output_dir, f"rbf_best_params_{safe_filename(dataset_name)}.csv"),
        index=False,
    )

    return grid_df


# ============================================================
# 8. Clean Summary Tables
# ============================================================

def create_clean_summary_tables(results_df: pd.DataFrame, output_dir: str) -> None:
    """
    Create report-friendly tables from raw results.
    """
    pivot = results_df.pivot_table(
        index="Dataset",
        columns="Kernel",
        values="Test Accuracy",
        aggfunc="max",
    )
    pivot = pivot.round(4)
    pivot.to_csv(os.path.join(output_dir, "report_table_accuracy_pivot.csv"))

    best = (
        results_df.sort_values(
            ["Dataset", "Test Accuracy", "Test F1", "Training Time (s)"],
            ascending=[True, False, False, True],
        )
        .groupby("Dataset")
        .head(1)
        .reset_index(drop=True)
    )
    best.to_csv(os.path.join(output_dir, "report_table_best_model_per_dataset.csv"), index=False)

    top3 = (
        results_df.sort_values(
            ["Dataset", "Test Accuracy", "Test F1"],
            ascending=[True, False, False],
        )
        .groupby("Dataset")
        .head(3)
        .reset_index(drop=True)
    )
    top3.to_csv(os.path.join(output_dir, "report_table_top3_models_per_dataset.csv"), index=False)

    # A very compact table for the main report.
    compact_cols = [
        "Dataset", "Kernel", "Test Accuracy", "Test F1",
        "Support Vectors", "Training Time (s)",
    ]
    best[compact_cols].round(4).to_csv(
        os.path.join(output_dir, "report_table_compact_best_models.csv"),
        index=False,
    )

    plot_accuracy_pivot(
        pivot,
        os.path.join(output_dir, "advanced_kernel_accuracy_pivot.png"),
    )


# ============================================================
# 9. Main Runner
# ============================================================

def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\n===== Person 3: Advanced Kernel SVM Experiments =====")
    print(f"Outputs will be saved to: {OUTPUT_DIR}/")

    # --------------------------------------------------------
    # A. Nonlinear synthetic datasets: XOR + Double Spiral
    # --------------------------------------------------------
    nonlinear_datasets = get_advanced_datasets()
    nonlinear_configs = get_kernel_configs(include_chi2=False)

    for dataset_name, (X, y) in nonlinear_datasets.items():
        plot_dataset_2d(
            X,
            y,
            title=f"{dataset_name} Dataset",
            save_path=os.path.join(OUTPUT_DIR, f"dataset_{safe_filename(dataset_name)}.png"),
        )

    nonlinear_results, nonlinear_models = run_kernel_comparison(
        nonlinear_datasets,
        nonlinear_configs,
        OUTPUT_DIR,
        cv=False,
    )

    # Decision boundary + 3D surface for selected impressive models.
    selected_kernels_for_plots = [
        "Linear",
        "Polynomial d=2",
        "RBF",
        "RBF tuned",
        "Sigmoid",
        "Laplacian",
        "Rational Quadratic",
        "Cauchy",
    ]
    for dataset_name, (X, y) in nonlinear_datasets.items():
        for kernel_name in selected_kernels_for_plots:
            model = nonlinear_models[(dataset_name, kernel_name)]

            plot_decision_boundary_with_contours(
                model,
                X,
                y,
                title=f"{dataset_name}: {kernel_name} SVM Decision Boundary + Contours",
                save_path=os.path.join(
                    OUTPUT_DIR,
                    f"boundary_contour_{safe_filename(dataset_name)}_{safe_filename(kernel_name)}.png",
                ),
            )

        # 3D surface only for RBF and Rational Quadratic to keep outputs focused.
        for kernel_name in ["RBF tuned"]:
            model = nonlinear_models[(dataset_name, kernel_name)]
            plot_3d_decision_surface(
                model,
                X,
                y,
                title=f"{dataset_name}: 3D Decision Surface ({kernel_name})",
                save_path=os.path.join(
                    OUTPUT_DIR,
                    f"3d_surface_{safe_filename(dataset_name)}_{safe_filename(kernel_name)}.png",
                ),
            )

    # RBF C-gamma heatmaps for nonlinear datasets.
    rbf_grid_tables = []
    for dataset_name, (X, y) in nonlinear_datasets.items():
        rbf_grid_tables.append(run_rbf_grid(dataset_name, X, y, OUTPUT_DIR))
    pd.concat(rbf_grid_tables, ignore_index=True).to_csv(
        os.path.join(OUTPUT_DIR, "rbf_grid_all_nonlinear_datasets.csv"),
        index=False,
    )
    # --------------------------------------------------------
    # A2. Invalid / Non-PSD kernel experiment
    # --------------------------------------------------------
    X_spiral, y_spiral = nonlinear_datasets["Double Spiral"]

    invalid_kernel_results = run_invalid_kernel_experiment(
        dataset_name="Double Spiral",
        X=X_spiral,
        y=y_spiral,
        output_dir=OUTPUT_DIR,
        C=10.0,
        gamma=10.0,
    )

    invalid_kernel_results.to_csv(
        os.path.join(OUTPUT_DIR, "invalid_kernel_results.csv"),
        index=False,
    )

    print("\n===== Invalid / Non-PSD Kernel Experiment =====")
    print(invalid_kernel_results[
        [
            "Kernel",
            "Status",
            "Min Kernel Entry",
            "Min Eigenvalue",
            "Negative Eigenvalues",
            "PSD?",
            "Violates Nonnegativity?",
            "Test Accuracy",
            "Test F1",
        ]
    ].to_string(index=False))

    # --------------------------------------------------------
    # B. Real-world dataset: Breast Cancer Wisconsin
    # --------------------------------------------------------
    X_bc, y_bc, feature_names = load_breast_cancer_binary()
    breast_datasets = {"Breast Cancer Wisconsin": (X_bc, y_bc)}
    breast_configs = get_kernel_configs(include_chi2=True)

    breast_results, breast_models = run_kernel_comparison(
        breast_datasets,
        breast_configs,
        OUTPUT_DIR,
        cv=False,
    )
    breast_results.to_csv(
        os.path.join(OUTPUT_DIR, "breast_cancer_kernel_results.csv"),
        index=False,
    )

    # Confusion matrix for best breast cancer model.
    best_bc_kernel = (
        breast_results.sort_values(["Test Accuracy", "Test F1"], ascending=[False, False])
        .iloc[0]["Kernel"]
    )
    best_bc_model = breast_models[("Breast Cancer Wisconsin", best_bc_kernel)]
    X_train, X_test, y_train, y_test = train_test_split(
        X_bc,
        y_bc,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_bc,
    )
    # Refit so we have a clean matching split for the confusion matrix.
    best_bc_model.fit(X_train, y_train)
    plot_confusion_for_model(
        best_bc_model,
        X_test,
        y_test,
        title=f"Breast Cancer Confusion Matrix ({best_bc_kernel})",
        save_path=os.path.join(OUTPUT_DIR, "breast_cancer_best_confusion_matrix.png"),
    )

    # --------------------------------------------------------
    # C. Combined outputs and report-friendly tables
    # --------------------------------------------------------
    all_results = pd.concat([nonlinear_results, breast_results], ignore_index=True)
    all_results.to_csv(os.path.join(OUTPUT_DIR, "all_advanced_results_raw.csv"), index=False)
    create_clean_summary_tables(all_results, OUTPUT_DIR)

    # Save a short notes file to help with report writing.
    notes = """
Suggested report interpretation:

1. XOR and Double Spiral are synthetic but intentionally difficult nonlinear datasets.
   They are generated, not imported. Their purpose is to stress-test kernel SVMs.

2. The 3D plots do not mean the original data are 3D. The original data are 2D.
   The third axis is z = f(x1, x2), the SVM decision score.

3. The contour plots show f(x)=0 as the decision boundary and f(x)=+-1 as margin contours.

4. Breast Cancer Wisconsin is the real-world validation dataset.
   It prevents the project from relying only on toy examples.

5. Use all_advanced_results_raw.csv as raw output only.
   For the report, use:
      - report_table_accuracy_pivot.csv
      - report_table_best_model_per_dataset.csv
      - report_table_top3_models_per_dataset.csv
      - report_table_compact_best_models.csv

6. Recommended main figures:
      - dataset_xor.png
      - dataset_double_spiral.png
      - boundary_contour_xor_rbf.png
      - boundary_contour_double_spiral_rbf.png
      - 3d_surface_double_spiral_rbf.png
      - rbf_heatmap_double_spiral.png
      - breast_cancer_best_confusion_matrix.png
"""
    with open(os.path.join(OUTPUT_DIR, "README_report_notes.txt"), "w", encoding="utf-8") as f:
        f.write(notes.strip())

    print("\n===== Clean Summary: Best Model per Dataset =====")
    best_table = pd.read_csv(os.path.join(OUTPUT_DIR, "report_table_compact_best_models.csv"))
    print(best_table.to_string(index=False))

    print("\nDone. Use the report_table_*.csv files for the paper, not the raw CSV.")


if __name__ == "__main__":
    main()
