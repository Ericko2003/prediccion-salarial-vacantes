"""
app.py - Interfaz del proyecto

Prediccion y Analisis de la Variacion Salarial en Vacantes Laborales Mediante Modelos de Machine Learning
(vacantes de Acapulco y Chilpancingo, Guerrero; fuentes: Adzuna y ENOE/INEGI).

Uso (desde la raiz del proyecto, con el venv activado y despues de correr `python ejecutar_todo.py`):
    streamlit run app.py
"""

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src" / "features"))
from variables_derivadas import agregar_variables, DESCRIPCION  # noqa: E402

DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
VERDE, VERDE_CLARO, ROJO = "#2F5233", "#8BA888", "#C0392B"
OTRA_EMPRESA = "Empresa nueva o que no está en la lista"

st.set_page_config(page_title="Predicción salarial - Guerrero", page_icon="💼", layout="wide")


# ---------------------------------------------------------------------------
# Carga de recursos (una sola vez)
# ---------------------------------------------------------------------------
@st.cache_resource
def cargar_modelo():
    modelo = joblib.load(MODELS / "modelo_final.joblib")
    prep = joblib.load(MODELS / "preprocesador.joblib")
    info = json.loads((MODELS / "modelo_final_info.json").read_text(encoding="utf-8"))
    columnas = [c for c in pd.read_csv(DATA / "train.csv", nrows=0).columns
                if c not in ("salario_promedio", "log_salario")]
    return modelo, prep, info, columnas


@st.cache_data
def cargar_datos():
    limpio = pd.read_csv(DATA / "dataset_limpio_adzuna.csv")
    vac = agregar_variables(limpio)
    enoe = pd.read_csv(DATA / "enoe_referencia.csv") if (DATA / "enoe_referencia.csv").exists() else None
    resultados = (pd.read_csv(REPORTS / "tabla_resultados_finales.csv")
                  if (REPORTS / "tabla_resultados_finales.csv").exists() else None)
    validacion = (pd.read_csv(REPORTS / "validacion_modelos.csv")
                  if (REPORTS / "validacion_modelos.csv").exists() else None)
    return limpio, vac, enoe, resultados, validacion


modelo, prep, info, columnas = cargar_modelo()
limpio, vac, enoe, resultados, validacion = cargar_datos()
con_salario = vac[vac["tiene_salario_publicado"]]
mediana_vacantes = con_salario["salario_promedio"].median()

# Error tipico del modelo: validacion repetida si existe, si no la validacion cruzada del ajuste
if validacion is not None and info["modelo"] in set(validacion["modelo"]):
    mae_modelo = float(validacion.set_index("modelo").loc[info["modelo"], "mae"])
    fuente_mae = "validación cruzada repetida 5x10"
else:
    mae_modelo = float(info["metricas"][info["modelo"]]["cv_mae"])
    fuente_mae = "validación cruzada de 5 pliegues"

# Salario minimo general mensual 2026 segun la ENOE 2026-T2 (columna `salario` del INEGI; ver log_enoe.md)
SALARIO_MINIMO_MENSUAL_2026 = 9582
salario_minimo_anual = SALARIO_MINIMO_MENSUAL_2026 * 12


FECHA_EXTRACCION = date(2026, 9, 25)

# Catalogo de puestos por area. Cada titulo se verifico contra las reglas de variables_derivadas.py:
# todos caen en el area indicada, por lo que el modelo los interpreta igual que en el entrenamiento.
CATALOGO = {
    "Ventas y crédito": ["Asesor de ventas", "Promotor de ventas", "Vendedor de mostrador", "Ejecutivo de crédito",
                         "Asesor de crédito", "Gestor de cobranza", "Ejecutivo de cuenta", "Coordinador de ventas",
                         "Supervisor de ventas", "Gerente comercial"],
    "Tienda y atención al cliente": ["Auxiliar de tienda", "Cajero de tienda", "Mesero", "Agente de atención al cliente",
                                     "Demostradora", "Jefe de turno de tienda", "Gerente de tienda"],
    "Logística y transporte": ["Chofer repartidor", "Auxiliar de almacén", "Operador de montacargas",
                               "Coordinador de logística", "Supervisor de ruta", "Jefe de almacén"],
    "Salud": ["Enfermero/a", "Técnico en enfermería", "Médico general", "Médico especialista",
              "Asesor de salud ocupacional"],
    "Educación": ["Profesor/a de inglés", "Profesor/a de matemáticas", "Profesor/a de apoyo escolar",
                  "Capacitador de personal"],
    "Mantenimiento y oficios": ["Auxiliar de mantenimiento", "Técnico en mantenimiento", "Técnico en aire acondicionado",
                                "Personal de limpieza", "Ayudante de taller", "Jefe de mantenimiento"],
    "Administración y profesional": ["Asistente de oficina", "Auxiliar de recursos humanos", "Reclutador",
                                     "Auditor interno", "Abogado", "Ingeniero civil", "Coordinador de marketing",
                                     "Supervisor de operaciones"],
}
AREA_INTERNA = {"Ventas y crédito": "Ventas y credito", "Tienda y atención al cliente": "Tienda y atencion al cliente",
                "Logística y transporte": "Logistica y transporte", "Salud": "Salud", "Educación": "Educacion",
                "Mantenimiento y oficios": "Mantenimiento y oficios",
                "Administración y profesional": "Administracion y profesional"}
OTRO_PUESTO = "✏️ Otro puesto (escribir el título)"
ANTIGUEDAD = {"Esta semana (0 a 7 días)": 3, "Hace 1 a 4 semanas": 15, "Hace 1 a 3 meses": 60,
              "Hace más de 3 meses": 120}
REQUISITOS = {"menciona_experiencia": "Pide experiencia previa", "requiere_titulo_profesional": "Requiere carrera profesional",
              "menciona_comisiones": "Ofrece comisiones o bonos", "es_temporal": "Es temporal / por tiempo definido"}


def predecir(titulo, empresa, industria, ciudad, tipo_empleo, fecha_pub, ajustes=None):
    nueva = pd.DataFrame([{
        "titulo_puesto": titulo, "empresa": empresa, "industria": industria,
        "ubicacion_ciudad": ciudad, "tipo_empleo": tipo_empleo,
        "fecha_publicacion": fecha_pub.isoformat(), "fecha_extraccion": FECHA_EXTRACCION.isoformat(),
    }])
    # Se calcula junto con el dataset para que `n_vacantes_empresa` cuente igual que al entrenar
    fila = agregar_variables(pd.concat([limpio, nueva], ignore_index=True)).iloc[[-1]].copy()
    # Requisitos marcados por el usuario (sustituyen a lo que se detecto en el titulo)
    for col, valor in (ajustes or {}).items():
        fila[col] = int(valor)
    cols = prep["cols_numericas"] + prep["cols_categoricas"]
    X = pd.DataFrame(prep["transformador"].transform(fila[cols]), columns=columnas)
    return float(modelo.predict(X)[0]), fila.iloc[0]


def pesos(x):
    return f"${x:,.0f}"


# ---------------------------------------------------------------------------
# Encabezado
# ---------------------------------------------------------------------------
st.title("Predicción y análisis salarial de vacantes en Guerrero")
st.caption(
    f"Modelo final: **{info['modelo']}** · {len(con_salario)} vacantes con salario de Acapulco y Chilpancingo "
    f"(Adzuna, marzo–septiembre 2026) · referencia externa: ENOE 2026-T2 (INEGI)"
)

tab_pred, tab_datos, tab_res, tab_acerca = st.tabs(
    ["🔮 Predecir salario", "📊 Explorar vacantes", "📈 Resultados del modelo", "ℹ️ Acerca del proyecto"])

# ---------------------------------------------------------------------------
# Pestana 1: Prediccion
# ---------------------------------------------------------------------------
with tab_pred:
    st.subheader("Estimar el salario de una vacante")
    st.caption("Elige las características de la vacante; el resultado se actualiza al momento.")
    col_form, col_res = st.columns([1, 1.2], gap="large")

    with col_form:
        st.markdown("**1. Puesto**")
        area = st.selectbox("Área de trabajo", list(CATALOGO), index=1)
        opciones_puesto = CATALOGO[area] + [OTRO_PUESTO]
        puesto = st.selectbox("Puesto", opciones_puesto,
                              index=len(CATALOGO[area]) - 1 if area == "Tienda y atención al cliente" else 0)
        if puesto == OTRO_PUESTO:
            titulo = st.text_input("Título del puesto", placeholder="Ej. Recepcionista de hotel")
        else:
            titulo = puesto

        st.markdown("**2. Requisitos que pide la vacante**")
        detectado = agregar_variables(pd.DataFrame([{
            "titulo_puesto": titulo or "-", "empresa": "-", "fecha_publicacion": FECHA_EXTRACCION.isoformat(),
            "fecha_extraccion": FECHA_EXTRACCION.isoformat()}])).iloc[0]
        rq1, rq2 = st.columns(2)
        ajustes = {}
        for i, (col_req, etiqueta) in enumerate(REQUISITOS.items()):
            ajustes[col_req] = (rq1 if i % 2 == 0 else rq2).checkbox(
                etiqueta, value=bool(detectado[col_req]), key=f"{col_req}_{titulo}")

        st.markdown("**3. Empresa y ubicación**")
        conteo_empresas = limpio["empresa"].value_counts()
        empresas = sorted(conteo_empresas.index, key=str.lower)
        empresa_sel = st.selectbox(
            "Empresa", [OTRA_EMPRESA] + empresas,
            format_func=lambda e: e if e == OTRA_EMPRESA else f"{e} ({conteo_empresas[e]} vacante{'s' if conteo_empresas[e] > 1 else ''})",
            help="Las empresas con muchas vacantes publicadas suelen ser cadenas grandes; el modelo usa ese dato.")
        ciudad = st.radio("Ciudad", sorted(limpio["ubicacion_ciudad"].unique()), horizontal=True)

        st.markdown("**4. Datos del anuncio**")
        industrias = sorted(limpio["industria"].unique())
        # Industria sugerida: la mas comun entre las vacantes reales del area elegida
        sugerida = con_salario.loc[con_salario["area_funcional"] == AREA_INTERNA[area], "industria"].mode()
        industria = st.selectbox("Industria (clasificación de Adzuna)", industrias,
                                 index=industrias.index(sugerida.iloc[0]) if len(sugerida) else 0, key=f"ind_{area}")
        tipos = [t for t in ["Tiempo completo", "Medio tiempo", "No especificado"] if t in set(limpio["tipo_empleo"])]
        tipo = st.radio("Tipo de empleo", tipos, horizontal=True)
        antiguedad = st.radio("¿Cuándo se publicó?", list(ANTIGUEDAD), horizontal=True)
        fecha = FECHA_EXTRACCION - timedelta(days=ANTIGUEDAD[antiguedad])

    with col_res:
        if not titulo or not titulo.strip():
            st.info("Escribe el título del puesto para obtener la estimación.")
        else:
            empresa = "Empresa nueva" if empresa_sel == OTRA_EMPRESA else empresa_sel
            pred, fila = predecir(titulo, empresa, industria, ciudad, tipo, fecha, ajustes)
            st.markdown(f"##### Salario estimado: *{titulo}*")
            m1, m2 = st.columns(2)
            m1.metric("Anual", pesos(pred), f"{pred / mediana_vacantes - 1:+.0%} vs. mediana de vacantes",
                      delta_color="off")
            m2.metric("Mensual", pesos(pred / 12))
            st.caption(f"Rango orientativo (± error promedio del modelo, {fuente_mae}): "
                       f"{pesos(max(pred - mae_modelo, 0))} – {pesos(pred + mae_modelo)} anuales.")

            # Comparacion con referencias
            ref_enoe = fila.get("ingreso_ref_enoe")
            fig, ax = plt.subplots(figsize=(6.2, 2.6))
            etiquetas = ["Esta vacante (estimado)", "Mediana de vacantes"]
            valores = [pred, mediana_vacantes]
            colores = [VERDE, VERDE_CLARO]
            if pd.notna(ref_enoe):
                etiquetas.append(f"ENOE: {fila['grupo_ocupacion_enoe']}")
                valores.append(ref_enoe)
                colores.append("#9E9E9E")
            ax.barh(etiquetas[::-1], valores[::-1], color=colores[::-1])
            if salario_minimo_anual:
                ax.axvline(salario_minimo_anual, color=ROJO, linestyle="--", linewidth=1, label="Salario mínimo 2026")
                ax.legend(fontsize=7, loc="lower right")
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8)
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

            st.markdown("##### Lo que el modelo entendió de la vacante")
            interpretacion = pd.DataFrame({
                "Variable": ["Nivel jerárquico", "Área funcional", "Grupo de ocupación (ENOE)",
                             "Pide experiencia", "Es temporal", "Menciona comisiones",
                             "Carrera profesional", "Vacantes de la empresa en el dataset"],
                "Valor": [fila["nivel_jerarquico"], fila["area_funcional"], fila["grupo_ocupacion_enoe"],
                          "Sí" if fila["menciona_experiencia"] else "No", "Sí" if fila["es_temporal"] else "No",
                          "Sí" if fila["menciona_comisiones"] else "No",
                          "Sí" if fila["requiere_titulo_profesional"] else "No", str(int(fila["n_vacantes_empresa"]))],
            })
            st.dataframe(interpretacion, hide_index=True, width="stretch")

    st.info(
        "**Cómo leer el resultado.** Es una estimación orientativa basada en 113 vacantes publicadas en línea; "
        f"el modelo se equivoca en promedio por unos {pesos(mae_modelo)} al año. No considera experiencia en años, "
        "escolaridad requerida ni la descripción completa del puesto (Adzuna no los entrega). "
        "Los salarios de tutorías (SuperProf) parecen tarifas por hora anualizadas y tienden a inflar las predicciones "
        "de educación."
    )

# ---------------------------------------------------------------------------
# Pestana 2: Explorar vacantes
# ---------------------------------------------------------------------------
with tab_datos:
    st.subheader("Vacantes con salario publicado")
    f1, f2, f3 = st.columns(3)
    sel_ciudad = f1.multiselect("Ciudad", sorted(con_salario["ubicacion_ciudad"].unique()))
    sel_nivel = f2.multiselect("Nivel jerárquico", sorted(con_salario["nivel_jerarquico"].unique()))
    sel_area = f3.multiselect("Área funcional", sorted(con_salario["area_funcional"].unique()))
    filtro = con_salario.copy()
    if sel_ciudad:
        filtro = filtro[filtro["ubicacion_ciudad"].isin(sel_ciudad)]
    if sel_nivel:
        filtro = filtro[filtro["nivel_jerarquico"].isin(sel_nivel)]
    if sel_area:
        filtro = filtro[filtro["area_funcional"].isin(sel_area)]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Vacantes", len(filtro))
    if len(filtro):
        k2.metric("Salario mediano anual", pesos(filtro["salario_promedio"].median()))
        k3.metric("Salario mediano mensual", pesos(filtro["salario_promedio"].median() / 12))
        k4.metric("Rango", f"{pesos(filtro['salario_promedio'].min())} – {pesos(filtro['salario_promedio'].max())}")

        g1, g2 = st.columns(2)
        with g1:
            fig, ax = plt.subplots(figsize=(5.5, 3.4))
            ax.hist(filtro["salario_promedio"], bins=15, color=VERDE, edgecolor="white")
            ax.axvline(filtro["salario_promedio"].median(), color=ROJO, linestyle="--", linewidth=1.2, label="Mediana")
            ax.set_xlabel("Salario anual (MXN)"); ax.set_ylabel("Vacantes"); ax.legend(fontsize=8)
            ax.set_title("Distribución del salario", fontsize=10)
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout(); st.pyplot(fig, width="stretch"); plt.close(fig)
        with g2:
            por_area = filtro.groupby("area_funcional")["salario_promedio"].median().sort_values()
            fig, ax = plt.subplots(figsize=(5.5, 3.4))
            ax.barh(por_area.index, por_area.values, color=VERDE_CLARO)
            ax.set_xlabel("Salario mediano anual (MXN)"); ax.set_title("Mediana por área funcional", fontsize=10)
            ax.tick_params(axis="y", labelsize=8)
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout(); st.pyplot(fig, width="stretch"); plt.close(fig)

        tabla = filtro[["titulo_puesto", "empresa", "ubicacion_ciudad", "industria", "nivel_jerarquico",
                        "area_funcional", "salario_promedio"]].rename(columns={
            "titulo_puesto": "Puesto", "empresa": "Empresa", "ubicacion_ciudad": "Ciudad", "industria": "Industria",
            "nivel_jerarquico": "Nivel", "area_funcional": "Área", "salario_promedio": "Salario anual"})
        st.dataframe(tabla.sort_values("Salario anual", ascending=False), hide_index=True, width="stretch",
                     column_config={"Salario anual": st.column_config.NumberColumn(format="$%,.0f")})
    else:
        st.warning("No hay vacantes con esos filtros.")

    if enoe is not None:
        st.subheader("Comparación con la ENOE (ingreso real de asalariados de tiempo completo)")
        tot = enoe[(enoe["dimension"] == "Total")].set_index("ambito")
        e1, e2, e3 = st.columns(3)
        e1.metric("Vacantes (mediana)", pesos(mediana_vacantes))
        if "Guerrero" in tot.index:
            e2.metric("ENOE Guerrero (mediana)", pesos(tot.loc["Guerrero", "mediana_anual"]))
        if "Acapulco" in tot.index:
            e3.metric("ENOE Acapulco (mediana)", pesos(tot.loc["Acapulco", "mediana_anual"]))
        st.caption("Las vacantes en línea ofrecen más que el ingreso típico del estado: representan al segmento formal "
                   "y urbano que publica en internet, no a todo el mercado laboral de Guerrero.")

# ---------------------------------------------------------------------------
# Pestana 3: Resultados del modelo
# ---------------------------------------------------------------------------
with tab_res:
    st.subheader("Desempeño de los modelos")
    if validacion is not None:
        st.markdown("**Validación cruzada repetida 5x10 (media e intervalo de confianza del 95%)**")
        v = validacion.copy()
        v["MAE"] = v.apply(lambda r: f"{pesos(r.mae)} [{pesos(r.mae_ic_inf)}, {pesos(r.mae_ic_sup)}]", axis=1)
        v["R²"] = v.apply(lambda r: f"{r.r2:.2f} [{r.r2_ic_inf:.2f}, {r.r2_ic_sup:.2f}]", axis=1)
        st.dataframe(v[["modelo", "MAE", "R²"]].rename(columns={"modelo": "Modelo"}), hide_index=True,
                     width="stretch")
    if resultados is not None:
        st.markdown("**Modelos iniciales y ajustados (conjunto de prueba y validación cruzada)**")
        r = resultados.copy()
        r["Modelo"] = r.apply(lambda x: x["modelo"] + (" ⭐ final" if x["final"] else ""), axis=1)
        st.dataframe(
            r[["Modelo", "mae_prueba", "r2_prueba", "mae_cv", "r2_cv"]].rename(columns={
                "mae_prueba": "MAE prueba", "r2_prueba": "R² prueba", "mae_cv": "MAE val. cruzada",
                "r2_cv": "R² val. cruzada"}),
            hide_index=True, width="stretch",
            column_config={"MAE prueba": st.column_config.NumberColumn(format="$%,.0f"),
                           "MAE val. cruzada": st.column_config.NumberColumn(format="$%,.0f"),
                           "R² prueba": st.column_config.NumberColumn(format="%.2f"),
                           "R² val. cruzada": st.column_config.NumberColumn(format="%.2f")})
    st.caption(f"MAE: error absoluto medio en pesos anuales. R²: proporción de la variación del salario que explica el "
               f"modelo. Hiperparámetros del modelo final ({info['modelo']}): {info['hiperparametros']}.")

    st.subheader("Gráficas")
    GRAFICAS = {
        "Resumen": ["14_resumen_final.png"],
        "Análisis exploratorio": ["01_distribucion_salarial.png", "02_salario_por_ciudad.png",
                                  "03_salario_por_industria.png", "09_salario_por_experiencia.png",
                                  "10_salario_por_area.png", "11_requisitos_titulo.png"],
        "Modelos": ["12_comparacion_modelos.png", "05_real_vs_predicho.png", "18_comparacion_validacion_repetida.png",
                    "19_ablacion.png", "21_curva_aprendizaje.png"],
        "Interpretación": ["06_importancia_variables.png", "22_importancia_permutacion_cv.png",
                           "23_dependencia_parcial.png", "13_prediccion_por_experiencia.png",
                           "08_error_por_ciudad.png", "24_analisis_errores.png", "20_sensibilidad.png"],
        "ENOE (INEGI)": ["15_vacantes_vs_enoe.png", "16_vacantes_vs_enoe_ocupacion.png",
                         "17_enoe_edad_escolaridad.png", "07_patrones_salariales.png"],
    }
    grupo = st.radio("Sección", list(GRAFICAS), horizontal=True)
    existentes = [g for g in GRAFICAS[grupo] if (FIG / g).exists()]
    if not existentes:
        st.info("Estas gráficas se generan al correr `python ejecutar_todo.py`.")
    for i in range(0, len(existentes), 2):
        cols = st.columns(2)
        for col, g in zip(cols, existentes[i:i + 2]):
            col.image(str(FIG / g), caption=g, width="stretch")

# ---------------------------------------------------------------------------
# Pestana 4: Acerca del proyecto
# ---------------------------------------------------------------------------
with tab_acerca:
    st.subheader("Sobre el proyecto")
    st.markdown(f"""
**Objetivo.** Predecir y analizar la variación salarial de las vacantes laborales publicadas en Acapulco y
Chilpancingo, Guerrero, mediante modelos de *machine learning* (Random Forest y XGBoost).

**Fuentes de datos**
- **Adzuna (API pública):** {len(limpio)} vacantes después de la limpieza, {len(con_salario)} con salario publicado.
- **ENOE 2026-T2 (INEGI):** ingreso de los asalariados de tiempo completo en Guerrero, usado como referencia externa
  y como variable del modelo (`ingreso_ref_enoe`).

**Variables del modelo ({len(prep['cols_categoricas']) + len(prep['cols_numericas'])})**
""")
    filas_var = [{"Variable": c, "Origen": "Adzuna", "Descripción": "Dato original de la vacante"}
                 for c in ("industria", "ubicacion_ciudad", "tipo_empleo")]
    filas_var += [{"Variable": c, "Origen": "ENOE (INEGI)" if c == "ingreso_ref_enoe" else "Derivada",
                   "Descripción": DESCRIPCION.get(c, "")}
                  for c in prep["cols_categoricas"] + prep["cols_numericas"]
                  if c not in ("industria", "ubicacion_ciudad", "tipo_empleo")]
    st.dataframe(pd.DataFrame(filas_var), hide_index=True, width="stretch")
    st.markdown("""
**Principales limitaciones**
- Pocos datos: 113 vacantes con salario, por lo que las métricas tienen márgenes de error amplios.
- Adzuna marca sus salarios como "estimados" y no entrega experiencia, escolaridad ni descripción del puesto.
- El nivel jerárquico y el área se infieren por palabras clave del título (no son un campo oficial).
- Los salarios de SuperProf parecen tarifas por hora anualizadas como si fueran de tiempo completo.
- El dataset representa a las vacantes publicadas en línea, no a todo el mercado laboral de Guerrero.

El código, los registros de cada etapa (`reports/log_*.md`) y la revisión final (`python ejecutar_todo.py`) están en
el repositorio del proyecto.
""")
