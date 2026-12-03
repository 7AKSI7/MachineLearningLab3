import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def _extract_variant_block(df_raw: pd.DataFrame, variant: int, target_col: str = "y") -> pd.DataFrame:
    """
    Извлекает блок столбцов конкретного варианта из таблицы с двухуровневым заголовком:
    в строке 0 указан 'Вариант N' (начиная со столбца целевой переменной 'y' или первого столбца варианта),
    в строке 1 указаны имена столбцов ('y' и 5 признаков: 'a', 'b', 'c', 'd', 'e'), со строки 2 идут данные.
    """
    target_label = f"вариант {variant}"
    var_col_indices = [
        idx for idx, val in enumerate(df_raw.iloc[0])
        if str(val).strip().lower() == target_label
    ]

    if var_col_indices:
        start_col = var_col_indices[0]
        # Определяем конец блока варианта: либо до следующего 'Вариант ...', либо +6 столбцов (y + 5 признаков)
        next_vars = [idx for idx in range(start_col + 1, df_raw.shape[1]) if str(df_raw.iloc[0, idx]).strip().lower().startswith("вариант")]
        end_col = min(next_vars[0], start_col + 6) if next_vars else min(df_raw.shape[1], start_col + 6)

        subheaders = [str(x).strip() for x in df_raw.iloc[1, start_col:end_col].tolist()]
        block = df_raw.iloc[2:, start_col:end_col].copy()

        # Убираем пустые/служебные столбцы-разделители
        clean_cols = []
        keep_positions = []
        for pos, name in enumerate(subheaders):
            if name and name.lower() not in {"nan", "none", ""}:
                clean_cols.append(name)
                keep_positions.append(pos)

        block = block.iloc[:, keep_positions].copy()
        block.columns = clean_cols
        return block

    # Запасной вариант: стандартное чтение с заголовком в 0-й строке
    df = pd.read_excel(df_raw.attrs["excel_path"], sheet_name=df_raw.attrs["sheet_name"])
    for col in df.columns:
        if str(col).strip().lower() in {"variant", "var", "вариант", "номер варианта"}:
            df = df[df[col] == variant].drop(columns=[col])
            break
    return df


def load_variant_dataset(excel_path, variant: int = 7, target_col: str = "y", add_features: bool = True):
    """Загружает Lab3_Dataset.xlsx из data/ и выделяет признаки варианта + целевую переменную."""
    xls = pd.ExcelFile(excel_path)
    sheet_name = str(variant) if str(variant) in xls.sheet_names else xls.sheet_names[0]
    df_raw = pd.read_excel(excel_path, sheet_name=sheet_name, header=None)
    df_raw.attrs["excel_path"] = excel_path
    df_raw.attrs["sheet_name"] = sheet_name

    df = _extract_variant_block(df_raw, variant=variant, target_col=target_col)

    if target_col not in df.columns:
        raise ValueError(f"Целевой столбец '{target_col}' не найден. Доступные столбцы: {list(df.columns)}")

    feature_cols = [c for c in df.columns if c != target_col]
    if len(feature_cols) > 5:
        var_cols = [c for c in feature_cols if f"_{variant}" in str(c) or f"v{variant}" in str(c).lower()]
        feature_cols = var_cols[:5] if len(var_cols) >= 5 else feature_cols[:5]

    df = df[feature_cols + [target_col]].apply(pd.to_numeric, errors="coerce").dropna().reset_index(drop=True)

    if add_features:
        first_feat = feature_cols[0]
        df[f"{first_feat}_roll3"] = df[first_feat].rolling(window=3, min_periods=1).mean()
        df[f"{first_feat}_diff1"] = df[first_feat].diff().fillna(0.0)

    all_feature_cols = [c for c in df.columns if c != target_col]
    return df, all_feature_cols, target_col


def make_shifted_arrays(df: pd.DataFrame, feature_cols: list[str], target_col: str, horizon: int = 1):
    """Формирует пары (X_t, Y_{t+1..t+horizon})."""
    X_raw = df[feature_cols].to_numpy(dtype=np.float64)
    y_raw = df[target_col].to_numpy(dtype=np.float64)

    n_samples = len(df) - horizon
    if n_samples <= 10:
        raise ValueError("Слишком мало строк после сдвига временного ряда.")

    X = X_raw[:n_samples]
    Y = np.column_stack([y_raw[k : k + n_samples] for k in range(1, horizon + 1)])
    return X, Y


def split_train_val_test(X: np.ndarray, Y: np.ndarray, train_ratio: float = 0.70, val_ratio: float = 0.15):
    """Последовательное разбиение на train / val / test без перемешивания во времени."""
    n = len(X)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    idx_train = slice(0, n_train)
    idx_val = slice(n_train, n_train + n_val)
    idx_test = slice(n_train + n_val, n)

    return {
        "X_train": X[idx_train],
        "Y_train": Y[idx_train],
        "X_val": X[idx_val],
        "Y_val": Y[idx_val],
        "X_test": X[idx_test],
        "Y_test": Y[idx_test],
        "n_train": n_train,
        "n_val": n_val,
        "n_test": n - n_train - n_val,
    }


def scale_splits(splits: dict, use_scaling: bool = True):
    """Масштабирует X и Y строго по параметрам train-выборки."""
    if not use_scaling:
        return {
            **splits,
            "scaler_X": None,
            "scaler_Y": None,
        }

    scaler_X = StandardScaler()
    scaler_Y = StandardScaler()

    X_train_s = scaler_X.fit_transform(splits["X_train"])
    X_val_s = scaler_X.transform(splits["X_val"])
    X_test_s = scaler_X.transform(splits["X_test"])

    Y_train_s = scaler_Y.fit_transform(splits["Y_train"])
    Y_val_s = scaler_Y.transform(splits["Y_val"])
    Y_test_s = scaler_Y.transform(splits["Y_test"])

    return {
        **splits,
        "X_train": X_train_s,
        "X_val": X_val_s,
        "X_test": X_test_s,
        "Y_train": Y_train_s,
        "Y_val": Y_val_s,
        "Y_test": Y_test_s,
        "scaler_X": scaler_X,
        "scaler_Y": scaler_Y,
    }


def inverse_y(Y_scaled: np.ndarray, scaler_Y) -> np.ndarray:
    """Возвращает прогнозы/целевую переменную в исходный масштаб."""
    if scaler_Y is None:
        return Y_scaled
    return scaler_Y.inverse_transform(Y_scaled)
