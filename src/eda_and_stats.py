import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.linear_model import LinearRegression


def plot_all_series(df: pd.DataFrame, feature_cols: list[str], target_col: str, out_path):
    """Отображает все признаки и целевую переменную на одном графике."""
    fig, ax = plt.subplots(figsize=(12, 5))
    for col in feature_cols:
        ax.plot(df.index, df[col], label=str(col), alpha=0.8)
    ax.plot(df.index, df[target_col], label=f"Target ({target_col})", linewidth=2.0, color="black")
    ax.set_title("Все признаки и целевая переменная (Вариант 7)")
    ax.set_xlabel("Индекс наблюдения")
    ax.set_ylabel("Значение")
    ax.legend(loc="best", ncol=2, fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def compute_correlation_matrix(df: pd.DataFrame, feature_cols: list[str], target_col: str):
    """Считает матрицу корреляций и возвращает признак с макс. |corr| с целевой переменной."""
    corr_matrix = df[feature_cols + [target_col]].corr()
    target_corrs = corr_matrix[target_col].drop(labels=[target_col])
    best_feature = target_corrs.abs().idxmax()
    return corr_matrix, best_feature, float(target_corrs[best_feature])


def _nonlinear_model(X: np.ndarray, *params):
    n_cols = X.shape[1]
    a, b, c, d, e, bias = params[:6]
    linear_part = X @ np.array(params[6 : 6 + n_cols])
    x0 = X[:, 0]
    x1 = X[:, 1] if n_cols > 1 else X[:, 0]
    x1_clipped = np.clip(x1, -10.0, 10.0)
    return a * np.sin(b * x0 + c) + d * np.exp(e * x1_clipped) + linear_part + bias


def fit_statistical_regressions(splits_unscaled: dict, feature_cols: list[str], best_feature: str, out_dir):
    """Парная линейная, множественная линейная и нелинейная (curve_fit) регрессии."""
    X_tr = splits_unscaled["X_train"]
    y_tr = splits_unscaled["Y_train"][:, 0]
    X_va = splits_unscaled["X_val"]
    X_te = splits_unscaled["X_test"]
    y_te = splits_unscaled["Y_test"][:, 0]

    best_idx = feature_cols.index(best_feature)

    pair_model = LinearRegression().fit(X_tr[:, [best_idx]], y_tr)
    pair_preds = {
        "train": pair_model.predict(X_tr[:, [best_idx]]),
        "val": pair_model.predict(X_va[:, [best_idx]]),
        "test": pair_model.predict(X_te[:, [best_idx]]),
    }

    multi_model = LinearRegression().fit(X_tr, y_tr)
    multi_preds = {
        "train": multi_model.predict(X_tr),
        "val": multi_model.predict(X_va),
        "test": multi_model.predict(X_te),
    }

    n_cols = X_tr.shape[1]
    p0 = [1.0, 1.0, 0.0, 0.1, 0.1, float(np.mean(y_tr))] + [0.0] * n_cols
    popt, _ = curve_fit(_nonlinear_model, X_tr, y_tr, p0=p0, maxfev=20000)
    nonlin_preds = {
        "train": _nonlinear_model(X_tr, *popt),
        "val": _nonlinear_model(X_va, *popt),
        "test": _nonlinear_model(X_te, *popt),
    }

    _plot_approximation(
        x_feat=X_te[:, best_idx],
        y_actual=y_te,
        y_pred=pair_preds["test"],
        title=f"Парная линейная регрессия ({best_feature} -> y)",
        xlabel=best_feature,
        out_path=out_dir / "approx_pairwise_linear.png",
    )
    _plot_approximation(
        x_feat=np.arange(len(y_te)),
        y_actual=y_te,
        y_pred=multi_preds["test"],
        title="Множественная линейная регрессия (тест)",
        xlabel="Индекс тестовой выборки",
        out_path=out_dir / "approx_multiple_linear.png",
    )
    _plot_approximation(
        x_feat=np.arange(len(y_te)),
        y_actual=y_te,
        y_pred=nonlin_preds["test"],
        title="Нелинейная регрессия curve_fit (тест)",
        xlabel="Индекс тестовой выборки",
        out_path=out_dir / "approx_nonlinear_curve_fit.png",
    )

    return {
        "Pairwise Linear": pair_preds,
        "Multiple Linear": multi_preds,
        "Nonlinear (curve_fit)": nonlin_preds,
    }


def _plot_approximation(x_feat, y_actual, y_pred, title: str, xlabel: str, out_path):
    order = np.argsort(x_feat)
    x_s = np.asarray(x_feat)[order]
    y_a = np.asarray(y_actual)[order]
    y_p = np.asarray(y_pred)[order]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(x_s, y_a, color="tab:blue", label="Исходные данные (Actual)", alpha=0.75)
    ax.plot(x_s, y_p, color="tab:red", linestyle="--", linewidth=2.0, label="Аппроксимация / Прогноз")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Целевая переменная y")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
