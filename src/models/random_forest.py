import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from utils_datos import cargar_train_test, MODELS_DIR, REPORTS_DIR


# ---------------------------------------------------------------------------
# Scrum 33 - Implementar Random Forest
# ---------------------------------------------------------------------------
def crear_modelo_rf():
    """Define el Random Forest con hiperparametros conservadores (dataset chico)."""
    return RandomForestRegressor(
        n_estimators=200,   # numero de arboles
        max_depth=5,        # profundidad baja para evitar sobreajuste con pocos datos
        random_state=42,    # reproducible
    )


# ---------------------------------------------------------------------------
# Scrum 34 - Entrenar el modelo Random Forest
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    X_train, y_train, X_test, y_test = cargar_train_test()

    modelo = crear_modelo_rf()
    modelo.fit(X_train, y_train)

    pred_train = modelo.predict(X_train)
    pred_test = modelo.predict(X_test)
    mae_train, r2_train = mean_absolute_error(y_train, pred_train), r2_score(y_train, pred_train)
    mae_test, r2_test = mean_absolute_error(y_test, pred_test), r2_score(y_test, pred_test)

    joblib.dump(modelo, MODELS_DIR / "random_forest.joblib")

    importancias = (
        pd.Series(modelo.feature_importances_, index=X_train.columns)
        .sort_values(ascending=False)
        .head(8)
    )
    tabla_imp = "\n".join(f"- `{c}`: {v:.1%}" for c, v in importancias.items())

    texto = f"""# Evidencia: Random Forest (Scrums 33-34)

## Scrum 33 - Implementar Random Forest
Modelo: `RandomForestRegressor` de scikit-learn.
Hiperparametros: `n_estimators=200`, `max_depth=5`, `random_state=42` (los mismos de la corrida de referencia de `modelos_predictivos.py`).
Se usan valores conservadores porque solo hay {len(X_train)} registros de entrenamiento:
un bosque muy profundo memorizaria los datos en vez de aprender patrones.

## Scrum 34 - Entrenar el modelo Random Forest
Entrenado con {len(X_train)} registros y {X_train.shape[1]} columnas. Modelo guardado en `models/random_forest.joblib`.

| Conjunto | MAE (MXN) | R2 |
|---|---|---|
| Entrenamiento ({len(X_train)}) | ${mae_train:,.0f} | {r2_train:.2f} |
| Prueba ({len(X_test)}) | ${mae_test:,.0f} | {r2_test:.2f} |

Lectura: {"el modelo rinde mejor en entrenamiento que en prueba, senal de cierto sobreajuste, esperable con tan pocos datos." if r2_train - r2_test > 0.15 else "la diferencia entre entrenamiento y prueba es pequena."}
Con {len(X_test)} registros de prueba, estas metricas son una referencia preliminar.

## Variables con mayor importancia (top 8)
{tabla_imp}
"""
    (REPORTS_DIR / "log_random_forest.md").write_text(texto, encoding="utf-8")
    print(texto)
    print("Modelo guardado en:", MODELS_DIR / "random_forest.joblib")
