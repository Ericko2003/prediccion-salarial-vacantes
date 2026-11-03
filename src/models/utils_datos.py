"""
utils_datos.py
Funciones compartidas por los scripts de modelado (Scrums 31-35):
carga de train.csv / test.csv generados por src/features/preparar_dataset.py
"""

import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # carpeta raiz del proyecto
DATA_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

COLS_OBJETIVO = ["salario_promedio", "log_salario"]


def cargar_train_test():
    """Devuelve X_train, y_train, X_test, y_test (y = salario_promedio en MXN)."""
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    cols = [c for c in train.columns if c not in COLS_OBJETIVO]
    return train[cols], train["salario_promedio"], test[cols], test["salario_promedio"]
