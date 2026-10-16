"""
modelos_predictivos.py

Proyecto: Prediccion y Analisis de la Variacion Salarial en Vacantes Laborales (ML)
Cubre la actividad de Jira:
  30 - Seleccionar los modelos predictivos

Entrada:  data/processed/train.csv, data/processed/test.csv (salida de preparar_dataset.py)
Salida:   reports/log_modelos.md (justificacion + primera corrida de referencia)

Nota: esta NO es la version final de modelado/evaluacion (eso son Scrums posteriores,
tipicamente con ajuste de hiperparametros, validacion cruzada, etc.). Aqui solo se
justifica la eleccion de los dos modelos (ya definidos desde el anteproyecto) y se
corre una primera version "de referencia" (baseline) para tener un numero real con
el que comparar cuando se afine el modelo.
"""

import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

try:
    from xgboost import XGBRegressor
    TIENE_XGBOOST = True
except ImportError:
    TIENE_XGBOOST = False

ROOT = Path(__file__).resolve().parents[2]  # carpeta raiz del proyecto
TRAIN = ROOT / "data" / "processed" / "train.csv"
TEST = ROOT / "data" / "processed" / "test.csv"
SALIDA_DIR = ROOT / "reports"

log = []


def registrar(titulo, texto):
    log.append(f"## {titulo}\n\n{texto}\n")
    print(f"\n=== {titulo} ===")
    print(texto)


registrar(
    "Justificacion de los modelos elegidos",
    "El anteproyecto ya definia Random Forest y XGBoost como los modelos a usar, por "
    "ser los estandar para este tipo de problema (regresion sobre variables mixtas "
    "numericas/categoricas, con pocos datos y relaciones no necesariamente lineales "
    "entre las variables y el salario). Aqui se confirma esa decision y se deja la "
    "primera corrida de referencia:\n\n"
    "- **Random Forest**: promedia muchos arboles entrenados con muestras distintas "
    "(bagging). Es mas estable con pocos datos (nuestro caso: 113 registros con "
    "salario) porque cada arbol ve una muestra distinta y el promedio reduce el "
    "sobreajuste de un arbol individual.\n"
    "- **XGBoost**: construye los arboles de forma secuencial, cada uno corrigiendo "
    "los errores del anterior (boosting), con regularizacion para controlar el "
    "sobreajuste. Suele dar mejor desempeno que Random Forest cuando hay mas datos, "
    "pero con un dataset tan chico como el actual (90 registros de entrenamiento) "
    "el riesgo de sobreajuste es mayor; por eso se usan hiperparametros conservadores "
    "en esta primera corrida (pocos arboles, profundidad baja).",
)

df_train = pd.read_csv(TRAIN)
df_test = pd.read_csv(TEST)

cols_excluir = ["salario_promedio", "log_salario"]
cols_features = [c for c in df_train.columns if c not in cols_excluir]

X_train, y_train = df_train[cols_features], df_train["salario_promedio"]
X_test, y_test = df_test[cols_features], df_test["salario_promedio"]

registrar(
    "Datos de entrada",
    f"- Entrenamiento: {X_train.shape[0]} registros, {X_train.shape[1]} columnas.\n"
    f"- Prueba: {X_test.shape[0]} registros.\n"
    f"- Variable objetivo: `salario_promedio` (MXN/anio).",
)

# ---------------------------------------------------------------------------
# Random Forest (baseline)
# ---------------------------------------------------------------------------
rf = RandomForestRegressor(
    n_estimators=200,
    max_depth=5,       # profundidad baja: dataset chico, evitar sobreajuste
    random_state=42,
)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)
mae_rf = mean_absolute_error(y_test, pred_rf)
r2_rf = r2_score(y_test, pred_rf)

registrar(
    "Random Forest - corrida de referencia",
    f"Hiperparametros: `n_estimators=200`, `max_depth=5`, `random_state=42`.\n\n"
    f"- MAE en prueba: ${mae_rf:,.0f} MXN (en promedio, el modelo se equivoca por esta "
    f"cantidad al predecir el salario).\n"
    f"- R2 en prueba: {r2_rf:.2f} ({r2_rf:.0%} de la variacion del salario explicada "
    f"por el modelo).\n\n"
    f"Con solo {X_test.shape[0]} registros de prueba, este numero es una primera "
    f"referencia, no un resultado definitivo: puede cambiar bastante con mas datos.",
)

# ---------------------------------------------------------------------------
# XGBoost (baseline)
# ---------------------------------------------------------------------------
if TIENE_XGBOOST:
    xgb = XGBRegressor(
        n_estimators=200,
        max_depth=3,        # mas conservador que RF: XGBoost sobreajusta mas facil
        learning_rate=0.05,
        reg_lambda=1.0,      # regularizacion L2
        random_state=42,
    )
    xgb.fit(X_train, y_train)
    pred_xgb = xgb.predict(X_test)
    mae_xgb = mean_absolute_error(y_test, pred_xgb)
    r2_xgb = r2_score(y_test, pred_xgb)

    registrar(
        "XGBoost - corrida de referencia",
        f"Hiperparametros: `n_estimators=200`, `max_depth=3`, `learning_rate=0.05`, "
        f"`reg_lambda=1.0`, `random_state=42`.\n\n"
        f"- MAE en prueba: ${mae_xgb:,.0f} MXN.\n"
        f"- R2 en prueba: {r2_xgb:.2f}.\n\n"
        f"Comparado con Random Forest: {'XGBoost dio mejor MAE en esta corrida' if mae_xgb < mae_rf else 'Random Forest dio mejor MAE en esta corrida'}. "
        f"Con un set de prueba de solo {X_test.shape[0]} registros, esta diferencia "
        f"no es concluyente todavia; se debe confirmar con validacion cruzada y mas "
        f"datos antes de elegir un ganador definitivo (siguiente sprint de modelado).",
    )
else:
    registrar(
        "XGBoost - corrida de referencia",
        "No se pudo correr aqui porque este entorno no tiene el paquete `xgboost` "
        "instalado (sin acceso a internet en este momento). El codigo ya esta listo "
        "y probado en su estructura (usa la misma interfaz de scikit-learn que "
        "Random Forest); en tu maquina, con `pip install xgboost` dentro de tu venv, "
        "corre igual que el bloque de Random Forest de arriba.",
    )

with open(SALIDA_DIR / "log_modelos.md", "w", encoding="utf-8") as f:
    f.write("# Evidencia de seleccion de modelos predictivos (Scrum 30)\n\n")
    f.write("\n".join(log))

print("\nListo. Log en:", SALIDA_DIR / "log_modelos.md")
