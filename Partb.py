import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def split_train_test_by_rows(df: pd.DataFrame):
    """
    Assumption: column labels are row 0 (header).
    Use rows 501-630 (inclusive, 0-based indexing) as test set -> 130 samples.
    Remaining rows are training set -> 900 samples.
    """
    test = df.iloc[501:631].copy()
    train = pd.concat([df.iloc[:501], df.iloc[631:]], axis=0).copy()
    return train, test

def standardize_fit(X_train: np.ndarray):
    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0, ddof=0)
    sigma = np.where(sigma == 0, 1.0, sigma)
    return mu, sigma

def standardize_transform(X: np.ndarray, mu: np.ndarray, sigma: np.ndarray):
    return (X - mu) / sigma

def minmax_fit(X_train: np.ndarray):
    x_min = X_train.min(axis=0)
    x_max = X_train.max(axis=0)
    denom = np.where((x_max - x_min) == 0, 1.0, (x_max - x_min))
    return x_min, denom

def minmax_transform(X: np.ndarray, x_min: np.ndarray, denom: np.ndarray):
    return (X - x_min) / denom

def mse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean((yhat - y) ** 2))

def r2_variance_explained(y: np.ndarray, yhat: np.ndarray) -> float:
    # VE / R-squared = 1 - MSE / Var(observed)
    var_y = float(np.var(y, ddof=0))
    if var_y == 0:
        return 0.0
    return 1.0 - mse(y, yhat) / var_y

# -----------------------------
# Gradient Descent Implementations
# -----------------------------
def gd_univariate(x: np.ndarray, y: np.ndarray, lr: float, iters: int):
    """
    Model: yhat = m*x + b
    Loss: MSE = mean((yhat - y)^2)
    Gradients:
      dm = (2/n) * sum((yhat - y) * x)
      db = (2/n) * sum(yhat - y)
    """
    n = len(y)
    m = 0.0
    b = 0.0
    losses = []
    for _ in range(iters):
        yhat = m * x + b
        err = yhat - y
        dm = (2.0 / n) * float(np.sum(err * x))
        db = (2.0 / n) * float(np.sum(err))
        m -= lr * dm
        b -= lr * db
        loss = mse(y, m * x + b)
        if not np.isfinite(loss):
            break
        losses.append(loss)
    return m, b, losses

def gd_multivariate(X: np.ndarray, y: np.ndarray, lr: float, iters: int):
    """
    Model: yhat = X @ w + b
    Loss: MSE
    Gradients:
      dw = (2/n) * X.T @ (yhat - y)
      db = (2/n) * sum(yhat - y)
    """
    n, p = X.shape
    w = np.zeros(p, dtype=float)
    b = 0.0
    losses = []
    for _ in range(iters):
        yhat = X @ w + b
        err = yhat - y
        dw = (2.0 / n) * (X.T @ err)
        db = (2.0 / n) * float(np.sum(err))
        w -= lr * dw
        b -= lr * db
        loss = mse(y, X @ w + b)
        if not np.isfinite(loss):
            break
        losses.append(loss)
    return w, b, losses

# -----------------------------
# Hyperparameter search functions
# -----------------------------
def search_univariate(x_tr, y_tr, x_te, y_te, lr_list, it_list):
    best = None
    for lr in lr_list:
        for iters in it_list:
            m, b, losses = gd_univariate(x_tr, y_tr, lr, iters)

            # NEW: skip diverged runs (overflow -> inf/nan loss)
            if len(losses) == 0 or (not np.isfinite(losses[-1])):
                continue

            yhat_tr = m * x_tr + b
            yhat_te = m * x_te + b

            # NEW: extra safety (in case yhat becomes inf/nan)
            if (not np.all(np.isfinite(yhat_tr))) or (not np.all(np.isfinite(yhat_te))):
                continue

            r2_tr = r2_variance_explained(y_tr, yhat_tr)
            if (best is None) or (r2_tr > best["r2_tr"]):
                best = dict(
                    m=m, b=b, lr=lr, iters=iters, losses=losses,
                    mse_tr=mse(y_tr, yhat_tr), r2_tr=r2_tr,
                    mse_te=mse(y_te, yhat_te), r2_te=r2_variance_explained(y_te, yhat_te)
                )

    if best is None:
        raise RuntimeError("All univariate GD runs diverged (try smaller learning rates).")

    return best

def search_multivariate(X_tr, y_tr, X_te, y_te, lr_list, it_list):
    best = None
    for lr in lr_list:
        for iters in it_list:
            w, b, losses = gd_multivariate(X_tr, y_tr, lr, iters)

            # NEW: skip diverged runs
            if len(losses) == 0 or (not np.isfinite(losses[-1])):
                continue

            yhat_tr = X_tr @ w + b
            yhat_te = X_te @ w + b

            # NEW: extra safety
            if (not np.all(np.isfinite(yhat_tr))) or (not np.all(np.isfinite(yhat_te))):
                continue

            r2_tr = r2_variance_explained(y_tr, yhat_tr)
            if (best is None) or (r2_tr > best["r2_tr"]):
                best = dict(
                    w=w, b=b, lr=lr, iters=iters, losses=losses,
                    mse_tr=mse(y_tr, yhat_tr), r2_tr=r2_tr,
                    mse_te=mse(y_te, yhat_te), r2_te=r2_variance_explained(y_te, yhat_te)
                )

    if best is None:
        raise RuntimeError("All multivariate GD runs diverged (try smaller learning rates).")

    return best

# -----------------------------
# Main
# -----------------------------
def main(csv_path: str, use_minmax: bool = False):
    df = pd.read_csv(csv_path)
    import re

    df.columns = [c.strip() for c in df.columns]
    rename_map = {}
    for c in df.columns:
        c_low = c.lower()

        if c_low.startswith("cement"):
            rename_map[c] = "Cement"
        elif c_low.startswith("blast furnace slag"):
            rename_map[c] = "Blast Furnace Slag"
        elif c_low.startswith("fly ash"):
            rename_map[c] = "Fly Ash"
        elif c_low.startswith("water"):
            rename_map[c] = "Water"
        elif c_low.startswith("superplasticizer"):
            rename_map[c] = "Superplasticizer"
        elif c_low.startswith("coarse aggregate"):
            rename_map[c] = "Coarse Aggregate"
        elif c_low.startswith("fine aggregate"):
            rename_map[c] = "Fine Aggregate"
        elif c_low.startswith("age"):
            rename_map[c] = "Age"
        elif "compressive strength" in c_low:
            rename_map[c] = "Compressive Strength"

    df = df.rename(columns=rename_map)

    target_col = "Compressive Strength"
    feature_cols = [
        "Cement",
        "Blast Furnace Slag",
        "Fly Ash",
        "Water",
        "Superplasticizer",
        "Coarse Aggregate",
        "Fine Aggregate",
        "Age",
    ]

    missing = [col for col in feature_cols + [target_col] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns after renaming: {missing}\nCurrent columns: {list(df.columns)}")


    target_col = "Compressive Strength"
    feature_cols = [
        "Cement",
        "Blast Furnace Slag",
        "Fly Ash",
        "Water",
        "Superplasticizer",
        "Coarse Aggregate",
        "Fine Aggregate",
        "Age",
    ]

    train_df, test_df = split_train_test_by_rows(df)

    X_tr_raw = train_df[feature_cols].to_numpy(dtype=float)
    y_tr = train_df[target_col].to_numpy(dtype=float)

    X_te_raw = test_df[feature_cols].to_numpy(dtype=float)
    y_te = test_df[target_col].to_numpy(dtype=float)

    # -------------------------
    # Set 1: standardized / normalized predictors, raw y
    # -------------------------
    if use_minmax:
        a, b = minmax_fit(X_tr_raw)
        X_tr = minmax_transform(X_tr_raw, a, b)
        X_te = minmax_transform(X_te_raw, a, b)
        transform_name = "min-max normalization"
    else:
        mu, sigma = standardize_fit(X_tr_raw)
        X_tr = standardize_transform(X_tr_raw, mu, sigma)
        X_te = standardize_transform(X_te_raw, mu, sigma)
        transform_name = "standardization"

    # Hyperparameter grids (tune if needed)
    lr_uni_set1 = [0.001, 0.005, 0.01, 0.05, 0.1]
    it_uni_set1 = [2000, 5000, 10000, 20000]

    lr_uni_set2 = [1e-8, 5e-8, 1e-7, 5e-7, 1e-6, 5e-6, 1e-5]
    it_uni_set2 = [20000, 50000, 100000]

    lr_multi_set1 = [0.001, 0.005, 0.01, 0.05]
    it_multi_set1 = [5000, 10000, 20000]

    lr_multi_set2 = [1e-8, 5e-8, 1e-7, 5e-7, 1e-6, 5e-6]
    it_multi_set2 = [50000, 100000, 200000]

    print("\n============================")
    print("Q1.1 Set 1 (Transformed predictors, raw y)")
    print(f"Transform: {transform_name} (fit on TRAIN only)")
    print("============================")

    uni_set1_results = {}
    for j, col in enumerate(feature_cols):
        best = search_univariate(X_tr[:, j], y_tr, X_te[:, j], y_te, lr_uni_set1, it_uni_set1)
        uni_set1_results[col] = best
        print(f"\n[{col}]  lr={best['lr']}  iters={best['iters']}")
        print(f"m={best['m']:.6f}  b={best['b']:.6f}")
        print(f"MSE train={best['mse_tr']:.6f}  R2 train={best['r2_tr']:.6f}")
        print(f"MSE test ={best['mse_te']:.6f}  R2 test ={best['r2_te']:.6f}")

    print("\n============================")
    print("Q1.2 Set 2 (Raw predictors, raw y)")
    print("============================")

    uni_set2_results = {}
    for j, col in enumerate(feature_cols):
        best = search_univariate(X_tr_raw[:, j], y_tr, X_te_raw[:, j], y_te, lr_uni_set2, it_uni_set2)
        uni_set2_results[col] = best
        print(f"\n[{col}]  lr={best['lr']}  iters={best['iters']}")
        print(f"m={best['m']:.10f}  b={best['b']:.6f}")
        print(f"MSE train={best['mse_tr']:.6f}  R2 train={best['r2_tr']:.6f}")
        print(f"MSE test ={best['mse_te']:.6f}  R2 test ={best['r2_te']:.6f}")

    print("\n============================")
    print("Q2.3 Set 1 (Multivariate, transformed predictors, raw y)")
    print("============================")
    best_multi_set1 = search_multivariate(X_tr, y_tr, X_te, y_te, lr_multi_set1, it_multi_set1)
    print(f"lr={best_multi_set1['lr']}  iters={best_multi_set1['iters']}")
    print("m vector (m1..m8):")
    for col, val in zip(feature_cols, best_multi_set1["w"]):
        print(f"  {col:20s}: {val:.6f}")
    print(f"b: {best_multi_set1['b']:.6f}")
    print(f"MSE train={best_multi_set1['mse_tr']:.6f}  R2 train={best_multi_set1['r2_tr']:.6f}")
    print(f"MSE test ={best_multi_set1['mse_te']:.6f}  R2 test ={best_multi_set1['r2_te']:.6f}")

    # Save loss curve figure (use this for Part D)
    plt.figure()
    plt.plot(best_multi_set1["losses"])
    plt.xlabel("Iteration")
    plt.ylabel("MSE Loss")
    plt.title("Loss vs Iterations (Multivariate Set 1)")
    plt.tight_layout()
    plt.savefig("loss_curve.png", dpi=200)
    plt.close()
    print("\nSaved: loss_curve.png")

    print("\n============================")
    print("Q2.4 Set 2 (Multivariate, raw predictors, raw y)")
    print("============================")
    best_multi_set2 = search_multivariate(X_tr_raw, y_tr, X_te_raw, y_te, lr_multi_set2, it_multi_set2)
    print(f"lr={best_multi_set2['lr']}  iters={best_multi_set2['iters']}")
    print("m vector (m1..m8):")
    for col, val in zip(feature_cols, best_multi_set2["w"]):
        print(f"  {col:20s}: {val:.10f}")
    print(f"b: {best_multi_set2['b']:.6f}")
    print(f"MSE train={best_multi_set2['mse_tr']:.6f}  R2 train={best_multi_set2['r2_tr']:.6f}")
    print(f"MSE test ={best_multi_set2['mse_te']:.6f}  R2 test ={best_multi_set2['r2_te']:.6f}")

if __name__ == "__main__":
    CSV_PATH = "data/Concrete_Data.csv"
    main(CSV_PATH, use_minmax=False)