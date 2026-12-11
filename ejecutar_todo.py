"""
ejecutar_todo.py

Proyecto: Prediccion y Analisis de la Variacion Salarial en Vacantes Laborales (ML)
Actividad del anteproyecto (Sprint 10):
  56 - Realizar revision final

Ejecuta todo el pipeline en orden, desde el CSV crudo de Adzuna hasta las tablas finales,
y despues verifica que cada salida exista y sea coherente. Genera reports/log_revision_final.md
con el resultado de cada paso y la evidencia de cada actividad del anteproyecto.

Uso (desde la raiz del proyecto, con el venv activado):
    python ejecutar_todo.py
"""

import subprocess
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
MODELS = ROOT / "models"
PROC = ROOT / "data" / "processed"

PASOS = [
    ("Limpieza (Scrums 14-19)", SRC / "etl" / "limpieza_dataset.py"),
    ("Fuente complementaria ENOE (INEGI)", SRC / "etl" / "enoe_referencia.py"),
    ("Preparacion y variables (Scrums 20-25)", SRC / "features" / "preparar_dataset.py"),
    ("Analisis exploratorio (Scrums 26-31)", SRC / "features" / "eda_salarios.py"),
    ("Seleccion de modelos (Scrum 32)", SRC / "models" / "modelos_predictivos.py"),
    ("Random Forest (Scrums 33-34)", SRC / "models" / "random_forest.py"),
    ("XGBoost (Scrums 35-36)", SRC / "models" / "xgboost_modelo.py"),
    ("Predicciones (Scrum 37)", SRC / "models" / "generar_predicciones.py"),
    ("Evaluacion MAE / R2 (Scrums 38-40)", SRC / "models" / "evaluacion_modelos.py"),
    ("Ajuste y modelo final (Scrums 41-43)", SRC / "models" / "ajuste_hiperparametros.py"),
    ("Interpretacion (Scrums 44-48)", SRC / "models" / "analisis_modelo_final.py"),
    ("Validacion experimental (ablacion, referencias, anidada, sensibilidad, Guerrero)",
     SRC / "models" / "validacion_investigacion.py"),
    ("Tablas y graficas finales (Scrum 52)", SRC / "models" / "tablas_graficas_finales.py"),
]

# Evidencia de cada actividad del anteproyecto que tiene una parte de codigo.
# Las actividades 1-10 y 49-57 son de planeacion/documentacion y se cubren en el reporte.
EVIDENCIA = {
    "11-13 Recoleccion y consolidacion": ["data/raw/adzuna/vacantes_guerrero_adzuna.csv", "reports/log_recoleccion.md",
                                          "src/etl/recoleccion_adzuna.py"],
    "3, 9, 12 Fuente complementaria ENOE": ["reports/log_enoe.md", "data/processed/enoe_referencia.csv",
                                           "data/processed/enoe_ocupacion_guerrero.csv"],
    "14-19 Limpieza de datos": ["reports/log_limpieza.md", "data/processed/dataset_limpio_adzuna.csv"],
    "20-25 Transformacion de datos": ["reports/log_preparacion.md", "data/processed/train.csv",
                                      "data/processed/test.csv", "models/preprocesador.joblib"],
    "26-31 Analisis exploratorio": ["reports/log_eda.md"],
    "32 Seleccionar los modelos": ["reports/log_modelos.md"],
    "33-34 Random Forest": ["reports/log_random_forest.md", "models/random_forest.joblib"],
    "35-36 XGBoost": ["reports/log_xgboost.md", "models/xgboost.joblib"],
    "37 Generar predicciones": ["reports/log_predicciones.md", "reports/predicciones_test.csv"],
    "38-40 MAE, R2 y comparacion": ["reports/log_evaluacion_modelos.md", "reports/metricas_modelos.csv"],
    "41-43 Ajuste y modelo final": ["reports/log_ajuste_hiperparametros.md", "models/modelo_final.joblib",
                                    "models/modelo_final_info.json"],
    "44-48 Interpretacion": ["reports/log_analisis_modelo_final.md"],
    "38-48 Validacion experimental": ["reports/log_validacion_investigacion.md", "reports/validacion_modelos.csv",
                                      "reports/validacion_ablacion.csv", "reports/validacion_guerrero.csv"],
    "52 Tablas y graficas finales": ["reports/tablas_finales.md", "reports/tabla_resultados_finales.csv"],
    "56 Revision final": ["reports/log_revision_final.md"],
}
FIGURAS = [f"{i:02d}" for i in range(1, 27)]


def ejecutar_pipeline():
    resultados = []
    for nombre, script in PASOS:
        print(f"-> {nombre}: {script.relative_to(ROOT)}")
        t0 = time.time()
        p = subprocess.run([sys.executable, script.name], cwd=script.parent,
                           capture_output=True, text=True, encoding="utf-8", errors="replace",
                           env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
        ok = p.returncode == 0
        resultados.append((nombre, script, ok, time.time() - t0))
        if not ok:
            print(p.stdout[-2000:])
            print(p.stderr[-3000:])
            print(f"FALLO en {nombre}; se detiene el pipeline.")
            break
    return resultados


def verificaciones():
    import joblib
    import pandas as pd

    checks = []
    df = pd.read_csv(PROC / "dataset_limpio_adzuna.csv")
    train, test = pd.read_csv(PROC / "train.csv"), pd.read_csv(PROC / "test.csv")
    n_sal = int(df["tiene_salario_publicado"].sum())
    checks.append(("Dataset limpio sin duplicados por id_vacante", not df["id_vacante"].duplicated().any()))
    checks.append((f"Entrenamiento + prueba = vacantes con salario ({len(train)} + {len(test)} = {n_sal})",
                   len(train) + len(test) == n_sal))
    checks.append(("Mismas columnas en entrenamiento y prueba", list(train.columns) == list(test.columns)))
    X_test = test.drop(columns=["salario_promedio", "log_salario"])
    for nombre in ("random_forest", "xgboost", "modelo_final"):
        m = joblib.load(MODELS / f"{nombre}.joblib")
        pred = m.predict(X_test)
        checks.append((f"`models/{nombre}.joblib` carga y predice {len(pred)} valores positivos",
                       len(pred) == len(test) and (pred > 0).all()))
    for f in FIGURAS:
        encontrados = list(FIG.glob(f"{f}_*.png"))
        checks.append((f"Grafica {f} existe ({encontrados[0].name if encontrados else 'no encontrada'})",
                       bool(encontrados)))
    return checks


if __name__ == "__main__":
    inicio = time.time()
    resultados = ejecutar_pipeline()
    pipeline_ok = all(ok for *_, ok, _ in resultados) and len(resultados) == len(PASOS)
    checks = verificaciones() if pipeline_ok else []

    tabla_pasos = "\n".join(
        f"| {n} | `{s.relative_to(ROOT).as_posix()}` | {'OK' if ok else 'FALLO'} | {t:.1f} s |"
        for n, s, ok, t in resultados)
    tabla_checks = "\n".join(f"- [{'OK' if ok else 'FALLA'}] {c}" for c, ok in checks)

    # Se escribe primero el log para que su propia evidencia (Scrum 56) exista al revisarla.
    (REPORTS / "log_revision_final.md").write_text("", encoding="utf-8")
    filas_ev = []
    for act, archivos in EVIDENCIA.items():
        falt = [a for a in archivos if not (ROOT / a).exists()]
        filas_ev.append(f"| {act} | {', '.join(f'`{a}`' for a in archivos)} | {'OK' if not falt else 'FALTA: ' + ', '.join(falt)} |")
    ev_ok = all("FALTA" not in f for f in filas_ev)
    todo_ok = pipeline_ok and all(ok for _, ok in checks) and ev_ok

    texto = f"""# Revision final (Scrum 56)

Fecha de ejecucion: {date.today().isoformat()}. Tiempo total: {time.time() - inicio:.0f} s.
Comando: `python ejecutar_todo.py` (desde la raiz del proyecto).

## 1. Ejecucion del pipeline completo
| Paso | Script | Resultado | Tiempo |
|---|---|---|---|
{tabla_pasos}

## 2. Verificaciones de coherencia
{tabla_checks if checks else '(no se ejecutaron porque el pipeline fallo)'}

## 3. Evidencia por actividad del anteproyecto
Las actividades 1-10 (planeacion y entorno) y 49-57 (documentacion y cierre) se cubren en el reporte.

| Actividades | Archivos de evidencia | Estado |
|---|---|---|
{chr(10).join(filas_ev)}

Actividades parciales por limitacion de la fuente (Adzuna no entrega experiencia ni habilidades):
27 y 46 (experiencia, aproximada con nivel jerarquico y mencion de experiencia en el titulo) y
30 (habilidades, aproximadas con requisitos mencionados en el titulo).

## Resultado global: {'TODO CORRECTO' if todo_ok else 'REVISAR'}
"""
    (REPORTS / "log_revision_final.md").write_text(texto, encoding="utf-8")
    print(texto)
    sys.exit(0 if todo_ok else 1)
