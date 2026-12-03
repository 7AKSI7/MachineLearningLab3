import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import BaggingRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor, plot_tree

from src.data_loader import inverse_y


def _evaluate_val_mse(model, X_val, y_val_true, scaler_Y):
    pred_val = inverse_y(model.predict(X_val).reshape(-1, 1), scaler_Y)[:, 0]
    return mean_squared_error(y_val_true, pred_val)


def _predict_all_splits(model, scaled_splits: dict, raw_splits: dict):
    scaler_Y = scaled_splits["scaler_Y"]
    return {
        "train": inverse_y(model.predict(scaled_splits["X_train"]).reshape(-1, 1), scaler_Y)[:, 0],
        "val": inverse_y(model.predict(scaled_splits["X_val"]).reshape(-1, 1), scaler_Y)[:, 0],
        "test": inverse_y(model.predict(scaled_splits["X_test"]).reshape(-1, 1), scaler_Y)[:, 0],
        "raw_y": {
            "train": raw_splits["Y_train"][:, 0],
            "val": raw_splits["Y_val"][:, 0],
            "test": raw_splits["Y_test"][:, 0],
        },
    }


def run_classical_and_ensemble_models(
    scaled_splits: dict,
    raw_splits: dict,
    feature_cols: list[str],
    out_dir,
    seed: int = 42,
):
    """Обучает KNN, SVR, Decision Tree, Random Forest, Bagging и Gradient Boosting с подбором гиперпараметров."""
    X_tr, y_tr = scaled_splits["X_train"], scaled_splits["Y_train"][:, 0]
    X_va, y_va_raw = scaled_splits["X_val"], raw_splits["Y_val"][:, 0]
    scaler_Y = scaled_splits["scaler_Y"]

    results = {}

    best_knn, best_mse = None, np.inf
    for k in [2, 3, 5, 7, 11, 15]:
        for weights in ["uniform", "distance"]:
            m = KNeighborsRegressor(n_neighbors=k, weights=weights).fit(X_tr, y_tr)
            mse = _evaluate_val_mse(m, X_va, y_va_raw, scaler_Y)
            if mse < best_mse:
                best_mse, best_knn = mse, m
    results["KNN"] = _predict_all_splits(best_knn, scaled_splits, raw_splits)

    best_svr, best_mse = None, np.inf
    for c_val in [0.1, 1.0, 10.0, 100.0]:
        for eps in [0.05, 0.1, 0.2]:
            m = SVR(kernel="rbf", C=c_val, epsilon=eps).fit(X_tr, y_tr)
            mse = _evaluate_val_mse(m, X_va, y_va_raw, scaler_Y)
            if mse < best_mse:
                best_mse, best_svr = mse, m
    results["SVR"] = _predict_all_splits(best_svr, scaled_splits, raw_splits)

    best_dt, best_mse = None, np.inf
    for depth in [2, 3, 4, 6, 8, None]:
        for min_leaf in [1, 3, 5, 10]:
            m = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=min_leaf, random_state=seed).fit(X_tr, y_tr)
            mse = _evaluate_val_mse(m, X_va, y_va_raw, scaler_Y)
            if mse < best_mse:
                best_mse, best_dt = mse, m
    results["Decision Tree"] = _predict_all_splits(best_dt, scaled_splits, raw_splits)

    fig, ax = plt.subplots(figsize=(18, 8))
    plot_tree(
        best_dt,
        feature_names=feature_cols,
        filled=True,
        rounded=True,
        max_depth=4,
        fontsize=8,
        ax=ax,
    )
    ax.set_title("Дендрограмма дерева решений (Decision Tree Regressor)")
    fig.tight_layout()
    fig.savefig(out_dir / "dendrogram_decision_tree.png", dpi=150)
    plt.close(fig)

    best_rf, best_mse = None, np.inf
    for n_est in [50, 150, 300]:
        for depth in [4, 8, None]:
            m = RandomForestRegressor(n_estimators=n_est, max_depth=depth, random_state=seed, n_jobs=-1).fit(X_tr, y_tr)
            mse = _evaluate_val_mse(m, X_va, y_va_raw, scaler_Y)
            if mse < best_mse:
                best_mse, best_rf = mse, m
    results["Random Forest"] = _predict_all_splits(best_rf, scaled_splits, raw_splits)

    best_bag, best_mse = None, np.inf
    for n_est in [30, 100, 200]:
        for max_s in [0.6, 0.8, 1.0]:
            m = BaggingRegressor(n_estimators=n_est, max_samples=max_s, random_state=seed, n_jobs=-1).fit(X_tr, y_tr)
            mse = _evaluate_val_mse(m, X_va, y_va_raw, scaler_Y)
            if mse < best_mse:
                best_mse, best_bag = mse, m
    results["Bagging"] = _predict_all_splits(best_bag, scaled_splits, raw_splits)

    best_gb, best_mse = None, np.inf
    for n_est in [50, 150, 300]:
        for lr in [0.03, 0.05, 0.1]:
            for depth in [2, 3, 5]:
                m = GradientBoostingRegressor(
                    n_estimators=n_est,
                    learning_rate=lr,
                    max_depth=depth,
                    random_state=seed,
                ).fit(X_tr, y_tr)
                mse = _evaluate_val_mse(m, X_va, y_va_raw, scaler_Y)
                if mse < best_mse:
                    best_mse, best_gb = mse, m
    results["Gradient Boosting"] = _predict_all_splits(best_gb, scaled_splits, raw_splits)

    return results
