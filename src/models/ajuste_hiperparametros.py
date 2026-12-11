"""
ajuste_hiperparametros.py

Proyecto: Prediccion y Analisis de la Variacion Salarial en Vacantes Laborales (ML)
Cubre las actividades de Jira:
  41 - Ajustar hiperparametros
  42 - Reentrenar los modelos
  43 - Seleccionar el modelo final

Metodo: busqueda en rejilla (GridSearchCV) con validacion cruzada de 5 pliegues SOLO sobre
el conjunto de entrenamiento. El conjunto de prueba no se usa para elegir nada: se usa una
sola vez, al final, para reportar el desempeno del modelo ya elegido.

Salida: models/modelo_final.joblib, models/modelo_final_info.json
        reports/log_ajuste_hiperparametros.md
"""

import json
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold

from utils_datos import cargar_train_test, MODELS_DIR, REPORTS_DIR

try:
    from xgboost import XGBRegressor
    TIENE_XGB = True
except ImportError:
    TIENE_XGB = False

X_train, y_train, X_test, y_test = cargar_train_test()
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# ---------------------------------------------------------------------------
# Scrum 41 - Ajustar hiperparametros (rejillas chicas: pocos datos)
# ---------------------------------------------------------------------------
busquedas = {
    "Random Forest": (
        RandomForestRegressor(random_state=42),
        {"n_estimators": [100, 200, 400],
         "max_depth": [3, 5, 8, None],
         "min_samples_leaf": [1, 2, 4]},
    ),
}
if TIENE_XGB:
    busquedas["XGBoost"] = (
        XGBRegressor(random_state=42),
        {"n_estimators": [100, 200, 400],
         "max_depth": [2, 3, 4],
         "learning_rate": [0.03, 0.05, 0.1],
         "reg_lambda": [1, 5]},
    )

resultados = {}
for nombre, (modelo, rejilla) in busquedas.items():
    # refit=True: al terminar, reentrena con TODO el entrenamiento usando la mejor
    # combinacion (esto es el Scrum 42, reentrenar).
    gs = GridSearchCV(modelo, rejilla, cv=kf, scoring="neg_mean_absolute_error", refit=True)
    gs.fit(X_train, y_train)
    i = gs.best_index_
    resultados[nombre] = {
        "modelo": gs.best_estimator_,
        "params": gs.best_params_,
        "cv_mae": -gs.cv_results_["mean_test_score"][i],
        "cv_mae_std": gs.cv_results_["std_test_score"][i],
        "combinaciones": len(gs.cv_results_["params"]),
    }

# ---------------------------------------------------------------------------
# Scrum 42 - Reentrenar: ya hecho por refit=True. Se evalua UNA vez en prueba.
# ---------------------------------------------------------------------------
for nombre, r in resultados.items():
    pred = r["modelo"].predict(X_test)
    r["test_mae"] = mean_absolute_error(y_test, pred)
    r["test_r2"] = r2_score(y_test, pred)

# ---------------------------------------------------------------------------
# Scrum 43 - Seleccionar el modelo final: menor MAE de validacion cruzada
# (NO se elige mirando el resultado de prueba)
# ---------------------------------------------------------------------------
ganador = min(resultados, key=lambda n: resultados[n]["cv_mae"])
g = resultados[ganador]
joblib.dump(g["modelo"], MODELS_DIR / "modelo_final.joblib")
(MODELS_DIR / "modelo_final_info.json").write_text(
    json.dumps({
        "modelo": ganador,
        "hiperparametros": g["params"],
        "metricas": {
            n: {"params": r["params"], "cv_mae": r["cv_mae"], "cv_mae_std": r["cv_mae_std"],
                "test_mae": r["test_mae"], "test_r2": r["test_r2"]}
            for n, r in resultados.items()
        },
    }, indent=2, default=str),
    encoding="utf-8",
)

filas = "\n".join(
    f"| {n} | {r['combinaciones']} | {r['params']} | ${r['cv_mae']:,.0f} (±${r['cv_mae_std']:,.0f}) | ${r['test_mae']:,.0f} | {r['test_r2']:.2f} |"
    for n, r in resultados.items()
)
aviso_xgb = "" if TIENE_XGB else "\nNota: xgboost no estaba instalado al correr este script, solo se ajusto Random Forest.\n"
dif = ""
if len(resultados) == 2:
    otros = [r for n, r in resultados.items() if n != ganador][0]
    dif = (f"\nDiferencia en MAE de validacion cruzada entre los dos modelos: "
           f"${abs(otros['cv_mae'] - g['cv_mae']):,.0f}. Si es menor que la desviacion estandar "
           f"(±${g['cv_mae_std']:,.0f}), la diferencia no es concluyente.\n")

texto = f"""# Evidencia: ajuste de hiperparametros y seleccion del modelo final (Scrums 41-43)

## Scrum 41 - Ajustar hiperparametros
GridSearchCV con validacion cruzada de 5 pliegues sobre {len(X_train)} registros de entrenamiento;
metrica de seleccion: MAE (menor es mejor).

| Modelo | Combinaciones probadas | Mejores hiperparametros | MAE validacion cruzada | MAE prueba | R2 prueba |
|---|---|---|---|---|---|
{filas}
{aviso_xgb}
## Scrum 42 - Reentrenar los modelos
Cada modelo se reentreno con todo el conjunto de entrenamiento usando su mejor combinacion
(refit=True) y se evaluo una sola vez en el conjunto de prueba ({len(X_test)} registros).

## Scrum 43 - Seleccionar el modelo final
**Modelo final: {ganador}** (menor MAE de validacion cruzada: ${g['cv_mae']:,.0f}). Guardado en `models/modelo_final.joblib`.
Criterio: se elige por validacion cruzada, no por el resultado de prueba, para no ajustar la eleccion a esos {len(X_test)} registros.
{dif}
Limitacion: con {len(X_train)} registros de entrenamiento, las diferencias entre combinaciones de hiperparametros
suelen estar dentro del ruido; el resultado es una referencia hasta contar con mas datos.
"""
(REPORTS_DIR / "log_ajuste_hiperparametros.md").write_text(texto, encoding="utf-8")
print(texto)
