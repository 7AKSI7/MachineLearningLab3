import re
from src.classical_models import run_classical_and_ensemble_models
from src.config import (
    DATA_PATH,
    HORIZON_MULTI,
    HORIZON_SHORT,
    NN_BATCH_SIZE,
    NN_EPOCHS_MULTI,
    NN_EPOCHS_SHORT,
    OUTPUT_DIR,
    RANDOM_SEED,
    RESULTS_EXCEL_PATH,
    TARGET_COL,
    TRAIN_RATIO,
    VAL_RATIO,
    VARIANT,
)
from src.data_loader import (
    load_variant_dataset,
    make_shifted_arrays,
    scale_splits,
    split_train_val_test,
)
from src.eda_and_stats import (
    compute_correlation_matrix,
    fit_statistical_regressions,
    plot_all_series,
)
from src.neural_models import run_neural_horizon
from src.plotting_and_report import (
    build_and_export_comparison,
    compute_metrics,
    plot_split_predictions_and_errors,
)


def _slugify(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", text).strip("_").lower()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Загрузка данных и EDA
    df, feature_cols, target_col = load_variant_dataset(
        DATA_PATH, variant=VARIANT, target_col=TARGET_COL, add_features=True
    )
    plot_all_series(df, feature_cols, target_col, OUTPUT_DIR / "all_series.png")
    _, best_feat, best_corr = compute_correlation_matrix(df, feature_cols, target_col)
    print(f"Лучший признак по |corr| с {target_col}: {best_feat} (corr = {best_corr:.4f})")

    # 2. Сдвиг на 1 шаг и разбиение (с масштабированием и без)
    X_1, Y_1 = make_shifted_arrays(df, feature_cols, target_col, horizon=HORIZON_SHORT)
    raw_splits_1 = split_train_val_test(X_1, Y_1, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO)
    scaled_splits_1 = scale_splits(raw_splits_1, use_scaling=True)
    unscaled_splits_1 = scale_splits(raw_splits_1, use_scaling=False)

    # 3. Базовые статистические / оптимизационные модели
    stat_preds = fit_statistical_regressions(raw_splits_1, feature_cols, best_feat, OUTPUT_DIR)

    metrics_scaled = {}
    metrics_unscaled = {}

    for name, preds in stat_preds.items():
        y_te = raw_splits_1["Y_test"][:, 0]
        m = compute_metrics(y_te, preds["test"])
        metrics_unscaled[name] = m
        metrics_scaled[name] = m
        plot_split_predictions_and_errors(
            name,
            {
                "train": preds["train"],
                "val": preds["val"],
                "test": preds["test"],
                "raw_y": {
                    "train": raw_splits_1["Y_train"][:, 0],
                    "val": raw_splits_1["Y_val"][:, 0],
                    "test": raw_splits_1["Y_test"][:, 0],
                },
            },
            OUTPUT_DIR,
            _slugify(name),
        )

    # 4. Одиночные модели и ансамбли (со скалированием и без)
    cls_scaled = run_classical_and_ensemble_models(
        scaled_splits_1, raw_splits_1, feature_cols, OUTPUT_DIR, seed=RANDOM_SEED
    )
    cls_unscaled = run_classical_and_ensemble_models(
        unscaled_splits_1, raw_splits_1, feature_cols, OUTPUT_DIR, seed=RANDOM_SEED
    )

    for name, data in cls_scaled.items():
        metrics_scaled[name] = compute_metrics(data["raw_y"]["test"], data["test"])
        plot_split_predictions_and_errors(name, data, OUTPUT_DIR, _slugify(name + "_scaled"))

    for name, data in cls_unscaled.items():
        metrics_unscaled[name] = compute_metrics(data["raw_y"]["test"], data["test"])

    # 5. Нейросети: горизонт 1 шаг и горизонт 7 шагов
    nn_1_scaled = run_neural_horizon(
        scaled_splits_1,
        raw_splits_1,
        horizon=HORIZON_SHORT,
        epochs=NN_EPOCHS_SHORT,
        batch_size=NN_BATCH_SIZE,
        out_dir=OUTPUT_DIR,
        seed=RANDOM_SEED,
    )
    nn_1_unscaled = run_neural_horizon(
        unscaled_splits_1,
        raw_splits_1,
        horizon=HORIZON_SHORT,
        epochs=NN_EPOCHS_SHORT,
        batch_size=NN_BATCH_SIZE,
        out_dir=OUTPUT_DIR,
        seed=RANDOM_SEED,
    )

    for name, data in nn_1_scaled.items():
        metrics_scaled[name] = compute_metrics(data["raw_y"]["test"], data["test"])
        print(f"{name} ({data.get('detail', '')}): параметров = {data['params']}")
        plot_split_predictions_and_errors(name, data, OUTPUT_DIR, _slugify(name))

    for name, data in nn_1_unscaled.items():
        metrics_unscaled[name] = compute_metrics(data["raw_y"]["test"], data["test"])

    X_7, Y_7 = make_shifted_arrays(df, feature_cols, target_col, horizon=HORIZON_MULTI)
    raw_splits_7 = split_train_val_test(X_7, Y_7, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO)
    scaled_splits_7 = scale_splits(raw_splits_7, use_scaling=True)
    unscaled_splits_7 = scale_splits(raw_splits_7, use_scaling=False)

    nn_7_scaled = run_neural_horizon(
        scaled_splits_7,
        raw_splits_7,
        horizon=HORIZON_MULTI,
        epochs=NN_EPOCHS_MULTI,
        batch_size=NN_BATCH_SIZE,
        out_dir=OUTPUT_DIR,
        seed=RANDOM_SEED,
    )
    nn_7_unscaled = run_neural_horizon(
        unscaled_splits_7,
        raw_splits_7,
        horizon=HORIZON_MULTI,
        epochs=NN_EPOCHS_MULTI,
        batch_size=NN_BATCH_SIZE,
        out_dir=OUTPUT_DIR,
        seed=RANDOM_SEED,
    )

    for name, data in nn_7_scaled.items():
        metrics_scaled[name] = compute_metrics(data["raw_y"]["test"], data["test"])
        print(f"{name} ({data.get('detail', '')}): параметров = {data['params']}")

    for name, data in nn_7_unscaled.items():
        metrics_unscaled[name] = compute_metrics(data["raw_y"]["test"], data["test"])

    # 6. Сводная таблица и экспорт в output/results_Comparison.xlsx
    df_comparison, best_model, worst_model = build_and_export_comparison(
        metrics_scaled, metrics_unscaled, RESULTS_EXCEL_PATH
    )
    print("\nСводная таблица результатов (тестовая выборка):")
    print(df_comparison.to_string(index=False))
    print(f"\nНаилучший метод по MSE (со скалированием): {best_model}")
    print(f"Наихудший метод по MSE (со скалированием): {worst_model}")
    print(f"Таблица сохранена в: {RESULTS_EXCEL_PATH}")


if __name__ == "__main__":
    main()