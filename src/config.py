from pathlib import Path

# Корень проекта (на уровень выше src/)
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"

DATA_PATH = DATA_DIR / "Lab3_Dataset.xlsx"
RESULTS_EXCEL_PATH = OUTPUT_DIR / "results_Comparison.xlsx"

VARIANT = 7
TARGET_COL = "y"

# Хронологическое разбиение временного ряда (на train >= 50%)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
# TEST_RATIO = 0.15 (остаток)

HORIZON_SHORT = 1
HORIZON_MULTI = 7
RANDOM_SEED = 42

# Параметры нейросетей (PyTorch)
NN_EPOCHS_SHORT = 80
NN_EPOCHS_MULTI = 100
NN_BATCH_SIZE = 32
