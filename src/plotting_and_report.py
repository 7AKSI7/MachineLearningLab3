import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_t = np.asarray(y_true, dtype=np.float64).ravel()
    y_p = np.asarray(y_pred, dtype=np.float64).ravel()
    mae = float(mean_absolute_error(y_t, y_p))
    mse = float(mean_squared_error(y_t, y_p))
    if np.std(y_t) == 0 or np.std(y_p) == 0:
        corr = 0.0
    else:
        corr = float(np.corrcoef(y_t, y_p)[0, 1])
    return {"MAE": mae, "MSE": mse, "Corr": corr}


def plot_split_predictions_and_errors(model_name: str, model_data: dict, out_dir, safe_name: str):
    """Строит графики Факт vs Прогноз и Ошибка по Train / Validation / Test."""
    y_tr_true = (
        np.asarray(model_data["raw_y"]["train"])[:, 0]
        if np.asarray(model_data["raw_y"]["train"]).ndim == 2
        else np.asarray(model_data["raw_y"]["train"])
    )
    y_va_true = (
        np.asarray(model_data["raw_y"]["val"])[:, 0]
        if np.asarray(model_data["raw_y"]["val"]).ndim == 2
        else np.asarray(model_data["raw_y"]["val"])
    )
    y_te_true = (
        np.asarray(model_data["raw_y"]["test"])[:, 0]
        if np.asarray(model_data["raw_y"]["test"]).ndim == 2
        else np.asarray(model_data["raw_y"]["test"])
    )

    y_tr_pred = (
        np.asarray(model_data["train"])[:, 0]
        if np.asarray(model_data["train"]).ndim == 2
        else np.asarray(model_data["train"])
    )
    y_va_pred = (
        np.asarray(model_data["val"])[:, 0]
        if np.asarray(model_data["val"]).ndim == 2
        else np.asarray(model_data["val"])
    )
    y_te_pred = (
        np.asarray(model_data["test"])[:, 0]
        if np.asarray(model_data["test"]).ndim == 2
        else np.asarray(model_data["test"])
    )

    n_tr = len(y_tr_true)
    n_va = len(y_va_true)
    n_te = len(y_te_true)

    idx_tr = np.arange(0, n_tr)
    idx_va = np.arange(n_tr, n_tr + n_va)
    idx_te = np.arange(n_tr + n_va, n_tr + n_va + n_te)

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(idx_tr, y_tr_true, label="Actual Train", color="tab:blue", linewidth=1.2)
    ax.plot(idx_tr, y_tr_pred, label="Predicted Train", color="tab:orange", linewidth=1.0, alpha=0.85)

    ax.plot(idx_va, y_va_true, label="Actual Validation", color="tab:green", linewidth=1.2)
    ax.plot(idx_va, y_va_pred, label="Predicted Validation", color="tab:red", linewidth=1.0, alpha=0.85)

    ax.plot(idx_te, y_te_true, label="Actual Test", color="tab:purple", linewidth=1.2)
    ax.plot(idx_te, y_te_pred, label="Predicted Test", color="tab:brown", linewidth=1.0, alpha=0.85)

    ax.axvline(n_tr, color="gray", linestyle="--", linewidth=1.2, label="Train/Validation Split")
    ax.axvline(n_tr + n_va, color="black", linestyle="--", linewidth=1.2, label="Validation/Test Split")

    ax.set_title(f"{model_name} — Прогноз по выборкам")
    ax.set_xlabel("Номер наблюдения")
    ax.set_ylabel("Значение y")
    ax.legend(loc="upper left", ncol=2, fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_dir / f"split_pred_{safe_name}.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(idx_tr, y_tr_true - y_tr_pred, label="Error Train", color="tab:blue", linewidth=1.0)
    ax.plot(idx_va, y_va_true - y_va_pred, label="Error Validation", color="tab:red", linewidth=1.0)
    ax.plot(idx_te, y_te_true - y_te_pred, label="Error Test", color="tab:brown", linewidth=1.0)
    ax.axhline(0.0, color="black", linewidth=0.9)

    ax.axvline(n_tr, color="gray", linestyle="--", linewidth=1.2, label="Train/Validation Split")
    ax.axvline(n_tr + n_va, color="black", linestyle="--", linewidth=1.2, label="Validation/Test Split")

    ax.set_title(f"{model_name} — Ошибка прогноза (Actual - Predicted)")
    ax.set_xlabel("Номер наблюдения")
    ax.set_ylabel("Ошибка")
    ax.legend(loc="upper left", ncol=2, fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_dir / f"split_err_{safe_name}.png", dpi=150)
    plt.close(fig)


def build_and_export_comparison(
    test_metrics_scaled: dict,
    test_metrics_unscaled: dict,
    excel_path,
):
    """Формирует сводную таблицу с/без масштабирования и сохраняет в output/results_Comparison.xlsx."""
    rows = []
    all_models = sorted(set(test_metrics_scaled.keys()) | set(test_metrics_unscaled.keys()))

    for name in all_models:
        s = test_metrics_scaled.get(name, {})
        u = test_metrics_unscaled.get(name, {})
        rows.append(
            {
                "Модель": name,
                "MAE (со скалированием)": s.get("MAE", np.nan),
                "MSE (со скалированием)": s.get("MSE", np.nan),
                "Corr (со скалированием)": s.get("Corr", np.nan),
                "MAE (без скалирования)": u.get("MAE", np.nan),
                "MSE (без скалирования)": u.get("MSE", np.nan),
                "Corr (без скалирования)": u.get("Corr", np.nan),
            }
        )

    df_res = pd.DataFrame(rows).sort_values(
        by="MSE (со скалированием)", ascending=True, na_position="last"
    ).reset_index(drop=True)
    df_res.to_excel(excel_path, index=False)

    valid_df = df_res.dropna(subset=["MSE (со скалированием)"]).reset_index(drop=True)
    best_model = valid_df.iloc[0]["Модель"] if len(valid_df) > 0 else "N/A"
    worst_model = valid_df.iloc[-1]["Модель"] if len(valid_df) > 0 else "N/A"
    return df_res, best_model, worst_model