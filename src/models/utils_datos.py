"""
utils_datos.py
Funciones compartidas por los scripts de modelado (Scrums 32-48):
  - carga de train.csv / test.csv generados por src/features/preparar_dataset.py
  - carga del dataset con todas las variables (para validacion cruzada sin fuga de informacion)
  - construccion de pipelines (preprocesamiento + modelo) y estadistica de validacion cruzada
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]  # carpeta raiz del proyecto
DATA_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "src" / "features"))
from variables_derivadas import (  # noqa: E402
    agregar_variables, CATEGORICAS_ORIGINALES, CATEGORICAS_DERIVADAS,
    BINARIAS_DERIVADAS, NUMERICAS_DERIVADAS, EXTERNAS,
)

COLS_OBJETIVO = ["salario_promedio", "log_salario"]
CATEGORICAS = CATEGORICAS_ORIGINALES + CATEGORICAS_DERIVADAS
NUMERICAS = BINARIAS_DERIVADAS + NUMERICAS_DERIVADAS + EXTERNAS


def cargar_train_test():
    """Devuelve X_train, y_train, X_test, y_test (y = salario_promedio en MXN)."""
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    cols = [c for c in train.columns if c not in COLS_OBJETIVO]
    return train[cols], train["salario_promedio"], test[cols], test["salario_promedio"]


def cargar_dataset_modelo():
    """Vacantes con salario publicado y todas las variables (sin transformar)."""
    df = agregar_variables(pd.read_csv(DATA_DIR / "dataset_limpio_adzuna.csv"))
    df = df[df["tiene_salario_publicado"]].reset_index(drop=True)
    df["es_superprof"] = df["empresa"].str.strip().str.lower() == "superprof"
    return df


def construir_pipeline(modelo, categoricas=CATEGORICAS, numericas=NUMERICAS):
    """Preprocesamiento + modelo en un solo objeto: al usarlo en validacion cruzada, el
    escalado y el one-hot se ajustan solo con los datos de entrenamiento de cada pliegue."""
    transformadores = []
    if numericas:
        transformadores.append(("num", StandardScaler(), list(numericas)))
    if categoricas:
        transformadores.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                                list(categoricas)))
    return Pipeline([("prep", ColumnTransformer(transformadores, remainder="drop")), ("modelo", modelo)])


def intervalo_corregido(puntajes, fraccion_prueba=0.2, confianza=0.95):
    """Media e intervalo de confianza de un puntaje de validacion cruzada repetida, con la
    correccion de Nadeau y Bengio (2003): los pliegues comparten datos de entrenamiento, asi
    que la varianza se infla por (1/k + n_prueba/n_entrenamiento)."""
    x = np.asarray(puntajes, float)
    k = len(x)
    var = np.var(x, ddof=1) * (1 / k + fraccion_prueba / (1 - fraccion_prueba))
    t = stats.t.ppf(0.5 + confianza / 2, k - 1)
    return x.mean(), x.mean() - t * np.sqrt(var), x.mean() + t * np.sqrt(var)


def prueba_t_corregida(puntajes_a, puntajes_b, fraccion_prueba=0.2):
    """Prueba t pareada corregida (Nadeau y Bengio, 2003) para comparar dos modelos evaluados
    en los mismos pliegues. Devuelve (diferencia media a - b, valor p bilateral)."""
    d = np.asarray(puntajes_a, float) - np.asarray(puntajes_b, float)
    k = len(d)
    var = np.var(d, ddof=1) * (1 / k + fraccion_prueba / (1 - fraccion_prueba))
    if var == 0:
        return d.mean(), 1.0
    t = d.mean() / np.sqrt(var)
    return d.mean(), float(2 * stats.t.sf(abs(t), k - 1))
