"""
enoe_referencia.py

Proyecto: Prediccion y Analisis de la Variacion Salarial en Vacantes Laborales (ML)
Fuente complementaria: Encuesta Nacional de Ocupacion y Empleo (ENOE), INEGI,
segundo trimestre de 2026 (abril-junio), tabla sociodemografica (SDEM).
Relacion con el anteproyecto: actividades 3 y 9 (fuentes de informacion), 12 (consolidar),
27 y 46 (experiencia: ingreso por edad), 28 (ubicacion) y 48 (interpretacion).

Para que se usa (NO se mezclan registros: la ENOE mide ingresos de trabajadores, Adzuna mide
salarios ofrecidos en vacantes):
  1. Referencia externa: comparar los salarios de las vacantes con el ingreso real de los
     trabajadores asalariados en Guerrero y Acapulco, y con el salario minimo.
  2. Variable predictora externa: ingreso mediano del grupo de ocupacion en Guerrero
     (`ingreso_ref_enoe`), asignado a cada vacante segun su grupo de ocupacion.
  3. Contexto para la experiencia (Adzuna no la entrega): ingreso por grupo de edad y
     escolaridad.

Universo de comparacion: poblacion de 15 anios y mas, residente, con entrevista completa
(r_def = 0, c_res en 1 y 3, criterio de INEGI), ocupada (clase2 = 1), subordinada y remunerada
(pos_ocu = 1), con ingreso reportado (ingocup > 0) y jornada de tiempo completo (hrsocup >= 35).
Todas las estadisticas usan el factor de expansion trimestral (fac_tri).

Entrada:  data/raw/enoe/ (si no existe, se descarga del sitio de INEGI)
Salida:   data/processed/enoe_referencia.csv          (tabla completa de referencias)
          data/processed/enoe_ocupacion_estado.csv    (ingreso por estado y grupo de ocupacion)
          data/processed/enoe_total_estado.csv        (ingreso total por estado)
          reports/figures/15_vacantes_vs_enoe.png
          reports/figures/16_vacantes_vs_enoe_ocupacion.png
          reports/figures/17_enoe_edad_escolaridad.png
          reports/log_enoe.md
"""

import sys
import urllib.request
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "features"))
from variables_derivadas import agregar_variables, GRUPOS_ENOE  # noqa: E402

URL = ("https://www.inegi.org.mx/contenidos/programas/enoe/15ymas/datosabiertos/2026/"
       "conjunto_de_datos_enoe_2026_2t_csv.zip")
RAW_DIR = ROOT / "data" / "raw" / "enoe"
ZIP = RAW_DIR / "enoe_2026_2t.zip"
SDEM = "conjunto_de_datos_sdem_enoe_2026_2t/conjunto_de_datos/conjunto_de_datos_sdem_enoe_2026_2t.csv"
PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)

ENT_GUERRERO, CD_ACAPULCO, MUN_CHILPANCINGO = 12, 13, 29
# Claves de entidad del INEGI (cve_ent) -> nombre usado en el dataset de vacantes
ESTADOS_INEGI = {
    1: "Aguascalientes", 2: "Baja California", 3: "Baja California Sur", 4: "Campeche", 5: "Coahuila",
    6: "Colima", 7: "Chiapas", 8: "Chihuahua", 9: "Ciudad de México", 10: "Durango", 11: "Guanajuato",
    12: "Guerrero", 13: "Hidalgo", 14: "Jalisco", 15: "Estado de México", 16: "Michoacán", 17: "Morelos",
    18: "Nayarit", 19: "Nuevo León", 20: "Oaxaca", 21: "Puebla", 22: "Querétaro", 23: "Quintana Roo",
    24: "San Luis Potosí", 25: "Sinaloa", 26: "Sonora", 27: "Tabasco", 28: "Tamaulipas", 29: "Tlaxcala",
    30: "Veracruz", 31: "Yucatán", 32: "Zacatecas",
}
MIN_MUESTRA = 30  # por debajo de esto se usa la referencia nacional del grupo
VERDE, VERDE_CLARO, GRIS, ROJO = "#2F5233", "#8BA888", "#9E9E9E", "#C0392B"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

ESCOLARIDAD = [(0, 6, "Hasta primaria (0-6)"), (7, 9, "Secundaria (7-9)"),
               (10, 12, "Media superior (10-12)"), (13, 30, "Superior (13+)")]
EDADES = {1: "15 a 24", 2: "25 a 44", 3: "45 a 64", 4: "65 y mas"}


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def cuantil_ponderado(valores, pesos, q):
    v, w = np.asarray(valores, float), np.asarray(pesos, float)
    orden = np.argsort(v)
    v, w = v[orden], w[orden]
    acum = np.cumsum(w) / w.sum()
    return float(v[min(np.searchsorted(acum, q), len(v) - 1)])


def resumen(datos):
    anual = datos["ingocup"] * 12
    return {
        "n_muestra": len(datos),
        "poblacion": int(datos["fac_tri"].sum()),
        "p25_anual": cuantil_ponderado(anual, datos["fac_tri"], 0.25),
        "mediana_anual": cuantil_ponderado(anual, datos["fac_tri"], 0.50),
        "p75_anual": cuantil_ponderado(anual, datos["fac_tri"], 0.75),
        "mediana_por_hora": cuantil_ponderado(datos["ing_x_hrs"], datos["fac_tri"], 0.50),
    }


def cargar_enoe():
    if not ZIP.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        print("Descargando ENOE 2026-2T de INEGI (~40 MB)...")
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=600) as r, open(ZIP, "wb") as f:
            f.write(r.read())
    cols = ["r_def", "c_res", "eda", "cve_ent", "cd_a", "cve_mun", "clase2", "pos_ocu", "emp_ppal",
            "c_ocu11c", "ingocup", "ing_x_hrs", "hrsocup", "anios_esc", "eda5c", "fac_tri", "salario"]
    with zipfile.ZipFile(ZIP) as z, z.open(SDEM) as f:
        d = pd.read_csv(f, usecols=cols, encoding="latin1", low_memory=False)
    for c in ("eda", "cve_mun"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


# ---------------------------------------------------------------------------
# Carga y universo
# ---------------------------------------------------------------------------
enoe = cargar_enoe()
n_total = len(enoe)
enoe = enoe[(enoe["r_def"] == 0) & enoe["c_res"].isin([1, 3]) & enoe["eda"].between(15, 98)]
sal_min_mensual = int(enoe.loc[enoe["cve_ent"] == ENT_GUERRERO, "salario"].mode()[0])
sub = enoe[(enoe["clase2"] == 1) & (enoe["pos_ocu"] == 1)]
falta_ingreso = 1 - (sub["ingocup"] > 0).mean()
tc = sub[(sub["ingocup"] > 0) & (sub["hrsocup"] >= 35)].copy()
tc["escolaridad"] = pd.cut(tc["anios_esc"].where(tc["anios_esc"] < 99),
                           bins=[e[0] - 0.5 for e in ESCOLARIDAD] + [30.5],
                           labels=[e[2] for e in ESCOLARIDAD])

ambitos = {
    "Nacional": tc,
    "Guerrero": tc[tc["cve_ent"] == ENT_GUERRERO],
    "Acapulco": tc[(tc["cve_ent"] == ENT_GUERRERO) & (tc["cd_a"] == CD_ACAPULCO)],
    "Chilpancingo (municipio)": tc[(tc["cve_ent"] == ENT_GUERRERO) & (tc["cve_mun"] == MUN_CHILPANCINGO)],
}

filas = []
for ambito, datos in ambitos.items():
    filas.append({"ambito": ambito, "dimension": "Total", "grupo": "Total", **resumen(datos)})
    for cod, nombre in GRUPOS_ENOE.items():
        g = datos[datos["c_ocu11c"] == cod]
        if len(g):
            filas.append({"ambito": ambito, "dimension": "Ocupacion", "grupo": nombre,
                          "c_ocu11c": cod, **resumen(g)})
    for cod, nombre in {1: "Informal", 2: "Formal"}.items():
        g = datos[datos["emp_ppal"] == cod]
        if len(g):
            filas.append({"ambito": ambito, "dimension": "Formalidad", "grupo": nombre, **resumen(g)})
    for cod, nombre in EDADES.items():
        g = datos[datos["eda5c"] == cod]
        if len(g):
            filas.append({"ambito": ambito, "dimension": "Edad", "grupo": nombre, **resumen(g)})
    for _, _, nombre in ESCOLARIDAD:
        g = datos[datos["escolaridad"] == nombre]
        if len(g):
            filas.append({"ambito": ambito, "dimension": "Escolaridad", "grupo": nombre, **resumen(g)})
ref = pd.DataFrame(filas)
ref.to_csv(PROC / "enoe_referencia.csv", index=False, encoding="utf-8-sig")

# Ingreso de referencia por estado y grupo de ocupacion (nacional si la muestra estatal es menor a 30)
nac_oc = {cod: resumen(tc[tc["c_ocu11c"] == cod]) for cod in GRUPOS_ENOE}
filas_oc, filas_tot_est = [], []
for cve, nombre_est in ESTADOS_INEGI.items():
    e = tc[tc["cve_ent"] == cve]
    filas_tot_est.append({"estado": nombre_est, **resumen(e)})
    for cod, nombre in GRUPOS_ENOE.items():
        g = e[e["c_ocu11c"] == cod]
        usa_est = len(g) >= MIN_MUESTRA
        r = resumen(g) if usa_est else nac_oc[cod]
        filas_oc.append({"estado": nombre_est, "c_ocu11c": cod, "grupo_ocupacion": nombre,
                         "ingreso_ref_enoe": r["mediana_anual"], "n_muestra": int(r["n_muestra"]),
                         "ambito_referencia": nombre_est if usa_est else "Nacional (muestra estatal < 30)"})
oc_est = pd.DataFrame(filas_oc)
oc_est.to_csv(PROC / "enoe_ocupacion_estado.csv", index=False, encoding="utf-8-sig")
tot_est = pd.DataFrame(filas_tot_est)
tot_est.to_csv(PROC / "enoe_total_estado.csv", index=False, encoding="utf-8-sig")
oc = oc_est[oc_est["estado"] == "Guerrero"]
pct_estatal = (oc_est["ambito_referencia"] != "Nacional (muestra estatal < 30)").mean()

# ---------------------------------------------------------------------------
# Comparacion con las vacantes
# ---------------------------------------------------------------------------
vac_nac = agregar_variables(pd.read_csv(PROC / "dataset_limpio_adzuna.csv"))
vac_nac = vac_nac[vac_nac["tiene_salario_publicado"]]
vac = vac_nac[vac_nac["ubicacion_estado"] == "Guerrero"]  # Guerrero: estado foco del estudio
sal_min_anual = sal_min_mensual * 12

# Validacion externa por estado: ¿las vacantes reflejan las diferencias salariales entre estados?
por_estado = (vac_nac.groupby("ubicacion_estado")["salario_promedio"].agg(["count", "median"])
              .join(tot_est.set_index("estado")["mediana_anual"]).dropna())
rho_est, p_est = __import__("scipy.stats", fromlist=["spearmanr"]).spearmanr(por_estado["median"], por_estado["mediana_anual"])
por_estado["razon"] = por_estado["median"] / por_estado["mediana_anual"]
fig, ax = plt.subplots(figsize=(7.5, 5.5))
ax.scatter(por_estado["mediana_anual"], por_estado["median"], color=VERDE_CLARO, s=por_estado["count"] * 1.5)
if "Guerrero" in por_estado.index:
    g_ = por_estado.loc["Guerrero"]
    ax.scatter([g_["mediana_anual"]], [g_["median"]], color=ROJO, s=g_["count"] * 1.5, label="Guerrero")
for est, r in por_estado.iterrows():
    ax.annotate(est, (r["mediana_anual"], r["median"]), fontsize=6.5, xytext=(3, 2), textcoords="offset points")
lim = [por_estado[["mediana_anual", "median"]].min().min() * 0.9, por_estado[["mediana_anual", "median"]].max().max() * 1.05]
ax.plot(lim, lim, "--", color=GRIS, linewidth=1, label="Vacantes = ENOE")
ax.set_xlabel("ENOE: ingreso anual mediano de asalariados TC (MXN)")
ax.set_ylabel("Adzuna: salario anual mediano de vacantes (MXN)")
ax.set_title(f"Vacantes vs. ENOE por estado (Spearman ρ = {rho_est:.2f})", fontweight="bold")
ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "25_vacantes_vs_enoe_por_estado.png", dpi=150); plt.close(fig)


def fila(ambito, dimension="Total", grupo="Total"):
    r = ref[(ref["ambito"] == ambito) & (ref["dimension"] == dimension) & (ref["grupo"] == grupo)]
    return r.iloc[0] if len(r) else None


comp = []
for nombre_vac, filtro, ambito in [
    ("Todas las vacantes (nacional)", None, "Nacional"),
    ("Vacantes de Guerrero", vac.index == vac.index, "Guerrero"),
    ("Vacantes de Acapulco", vac["ubicacion_ciudad"] == "Acapulco", "Acapulco"),
    ("Vacantes de Chilpancingo", vac["ubicacion_ciudad"] == "Chilpancingo", "Chilpancingo (municipio)"),
    ("Vacantes de Guerrero sin SuperProf", vac["empresa"].str.strip().str.lower() != "superprof", "Guerrero"),
]:
    v = vac_nac["salario_promedio"] if filtro is None else vac.loc[filtro, "salario_promedio"]
    e = fila(ambito)
    comp.append((nombre_vac, len(v), v.median(), ambito, int(e["n_muestra"]), e["mediana_anual"]))
tabla_comp = "\n".join(
    f"| {a} | {n} | ${mv:,.0f} | {b} | {ne} | ${me:,.0f} | {mv / me:.2f} |" for a, n, mv, b, ne, me in comp)
pct_bajo_minimo = (vac["salario_promedio"] < sal_min_anual).mean()
pct_cerca_minimo = vac["salario_promedio"].between(sal_min_anual * 0.95, sal_min_anual * 1.05).mean()

# Por grupo de ocupacion
por_grupo = vac.groupby("grupo_ocupacion_enoe")["salario_promedio"].agg(["count", "median"])
por_grupo = por_grupo.join(oc.set_index("grupo_ocupacion")[["ingreso_ref_enoe", "ambito_referencia"]])
por_grupo["razon"] = por_grupo["median"] / por_grupo["ingreso_ref_enoe"]
por_grupo = por_grupo.sort_values("count", ascending=False)
tabla_grupo = "\n".join(
    f"| {g} | {int(r['count'])} | ${r['median']:,.0f} | ${r['ingreso_ref_enoe']:,.0f} | {r['razon']:.2f} | {r['ambito_referencia']} |"
    for g, r in por_grupo.iterrows())

# SuperProf: tarifa implicita por hora vs. ENOE educacion
sp = vac[vac["empresa"].str.strip().str.lower() == "superprof"]["salario_promedio"]
hora_sp = (sp / 2080).median()
edu_gro = fila("Guerrero", "Ocupacion", GRUPOS_ENOE[2])

# Edad y escolaridad (Guerrero)
edad = ref[(ref["ambito"] == "Guerrero") & (ref["dimension"] == "Edad")]
esc = ref[(ref["ambito"] == "Guerrero") & (ref["dimension"] == "Escolaridad")]
form = ref[(ref["ambito"] == "Guerrero") & (ref["dimension"] == "Formalidad")]

# ---------------------------------------------------------------------------
# Graficas
# ---------------------------------------------------------------------------
g_ = tc[tc["cve_ent"] == ENT_GUERRERO]
fig, ax = plt.subplots(figsize=(8, 4.8))
x = np.linspace(0, 600000, 400)
for datos, pesos, etiqueta, color in [
    (vac["salario_promedio"].values, np.ones(len(vac)), f"Vacantes Adzuna (n={len(vac)})", VERDE),
    ((g_["ingocup"] * 12).values, g_["fac_tri"].values, f"ENOE Guerrero, asalariados TC (n={len(g_)})", GRIS),
]:
    orden = np.argsort(datos)
    acum = np.cumsum(pesos[orden]) / pesos.sum()
    ax.step(datos[orden], acum, where="post", label=etiqueta, color=color, linewidth=2)
ax.axvline(sal_min_anual, color=ROJO, linestyle="--", linewidth=1.2, label=f"Salario mínimo anual (${sal_min_anual:,.0f})")
ax.set_xlim(0, 600000)
ax.set_xlabel("Salario / ingreso anual (MXN)"); ax.set_ylabel("Proporción acumulada")
ax.set_title("Vacantes (salario ofrecido) vs. ENOE (ingreso real) en Guerrero", fontweight="bold")
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "15_vacantes_vs_enoe.png", dpi=150); plt.close(fig)

pg = por_grupo.sort_values("ingreso_ref_enoe")
fig, ax = plt.subplots(figsize=(9, 4.8))
yy = np.arange(len(pg))
ax.barh(yy - 0.2, pg["median"], 0.4, color=VERDE, label="Vacantes Adzuna (mediana)")
ax.barh(yy + 0.2, pg["ingreso_ref_enoe"], 0.4, color=GRIS, label="ENOE (mediana)")
ax.set_yticks(yy, [f"{g} (n={int(c)})" for g, c in zip(pg.index, pg["count"])])
ax.set_xlabel("MXN anuales"); ax.legend(fontsize=8)
ax.set_title("Salario de vacantes vs. ingreso ENOE por grupo de ocupación", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG / "16_vacantes_vs_enoe_ocupacion.png", dpi=150); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
axes[0].bar(edad["grupo"], edad["mediana_anual"], color=VERDE)
axes[0].set_title("Por grupo de edad (aprox. experiencia)"); axes[0].set_ylabel("Ingreso anual mediano (MXN)")
axes[1].bar([g.split(" (")[0] for g in esc["grupo"]], esc["mediana_anual"], color=VERDE_CLARO)
axes[1].set_title("Por escolaridad (años)")
for ax in axes:
    ax.axhline(sal_min_anual, color=ROJO, linestyle="--", linewidth=1)
fig.suptitle("ENOE 2026-2T, Guerrero: asalariados de tiempo completo", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG / "17_enoe_edad_escolaridad.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------------------
# Log
# ---------------------------------------------------------------------------
def md(tabla):
    return "\n".join(f"- {r.grupo}: mediana ${r.mediana_anual:,.0f}/anio (n={r.n_muestra})" for r in tabla.itertuples())


texto = f"""# Fuente complementaria: ENOE (INEGI), 2026 segundo trimestre

## Fuente y universo
- Archivo: datos abiertos ENOE 2026-2T, tabla SDEM ({n_total:,} registros). URL: {URL}
- Periodo: abril-junio 2026, que coincide con el periodo de publicacion de las vacantes (marzo-septiembre 2026).
- Universo: poblacion de 15+ anios residente con entrevista completa, ocupada, **subordinada y remunerada**,
  con ingreso reportado y **tiempo completo (35+ horas)**. Se usa el factor de expansion `fac_tri`.
- Tamanos de muestra: Guerrero {len(ambitos['Guerrero']):,}, Acapulco {len(ambitos['Acapulco']):,},
  Chilpancingo {len(ambitos['Chilpancingo (municipio)']):,} (Chilpancingo no es ciudad autorrepresentada en la
  ENOE; su cifra es solo indicativa).
- Limitacion de la ENOE: {falta_ingreso:.0%} de los asalariados no reporta ingreso; se excluyen.
- La ENOE y Adzuna **no se mezclan**: la ENOE mide lo que ganan los trabajadores; Adzuna, lo que ofrecen las vacantes.

## 1. Las vacantes frente al ingreso real (validacion externa)
| Vacantes | n | Mediana vacantes | Referencia ENOE | n ENOE | Mediana ENOE | Razon |
|---|---|---|---|---|---|---|
{tabla_comp}

- Salario minimo general 2026 (columna `salario` de la ENOE): ${sal_min_mensual:,} mensuales = ${sal_min_anual:,} anuales.
- En Guerrero, {pct_bajo_minimo:.0%} de las vacantes ofrece menos del salario minimo anual y {pct_cerca_minimo:.0%} esta a +/-5% de el.
- Lectura: las vacantes ofrecen salarios mayores que el ingreso tipico de los asalariados. Esto es esperable (las
  vacantes en linea se concentran en empleo formal y urbano, y la ENOE incluye informalidad), pero tambien indica
  que el dataset **no representa a todo el mercado laboral**, sino al segmento que publica en linea. Asalariados
  formales vs. informales en Guerrero:
{md(form)}
- Grafica: `figures/15_vacantes_vs_enoe.png` (Guerrero).

## 1b. Validacion externa por estado
Si las vacantes reflejan el mercado laboral, los estados donde la ENOE registra mayores ingresos tambien deberian
tener vacantes mejor pagadas. Correlacion de Spearman entre la mediana de las vacantes y la mediana ENOE de los
{len(por_estado)} estados: **rho = {rho_est:.2f} (p = {p_est:.3f})**. {"Hay una relacion positiva significativa: las vacantes si reflejan las diferencias salariales entre estados." if p_est < 0.05 and rho_est > 0 else "La relacion no es significativa: con unas 50 vacantes por estado, la mediana estatal de las vacantes es ruidosa y no reproduce bien las diferencias entre estados que mide la ENOE."}
Razon vacantes/ENOE: mediana {por_estado['razon'].median():.2f} (de {por_estado['razon'].min():.2f} en {por_estado['razon'].idxmin()} a {por_estado['razon'].max():.2f} en {por_estado['razon'].idxmax()}); Guerrero: {por_estado['razon'].get('Guerrero', float('nan')):.2f}.
Grafica: `figures/25_vacantes_vs_enoe_por_estado.png`. Tabla por estado: `data/processed/enoe_total_estado.csv`.

## 2. Comparacion por grupo de ocupacion (Guerrero)
Cada vacante se asigno a uno de los grupos de ocupacion de la ENOE (`c_ocu11c`) a partir de su nivel
jerarquico y area funcional (ver `variables_derivadas.py`). La referencia es la mediana del grupo **en el estado de
la vacante**; si la muestra estatal del grupo es menor a {MIN_MUESTRA}, se usa la mediana nacional
({pct_estatal:.0%} de las combinaciones estado-grupo tienen muestra estatal suficiente). Tabla completa:
`data/processed/enoe_ocupacion_estado.csv`.

| Grupo de ocupacion | Vacantes | Mediana vacantes | Mediana ENOE | Razon | Referencia |
|---|---|---|---|---|---|
{tabla_grupo}

Grafica: `figures/16_vacantes_vs_enoe_ocupacion.png`. Esta mediana de la ENOE se agrega al modelo como la
variable `ingreso_ref_enoe` (fuente externa, no usa el salario de la vacante, por lo que no hay fuga de informacion).

## 3. SuperProf frente a la ENOE
- Las {len(sp)} vacantes de SuperProf tienen una mediana anual de ${sp.median():,.0f}. Divididas entre 2,080 horas
  (40 h x 52 semanas) equivalen a **${hora_sp:,.0f} por hora**, una tarifa tipica de clase particular.
- Los trabajadores de la educacion asalariados de tiempo completo en Guerrero ganan una mediana de
  ${edu_gro['mediana_anual']:,.0f}/anio (${edu_gro['mediana_por_hora']:,.0f} por hora; n={int(edu_gro['n_muestra'])}, muestra chica). A nivel
  nacional la mediana del grupo es ${fila('Nacional', 'Ocupacion', GRUPOS_ENOE[2])['mediana_anual']:,.0f}/anio.
- Conclusion: el salario anual de SuperProf es aproximadamente {sp.median() / edu_gro['mediana_anual']:.1f} veces el de la ENOE para
  educacion; lo mas probable es que Adzuna haya anualizado una tarifa por hora como si fuera tiempo completo.
  Se considera un sesgo de la fuente y se analiza su efecto en el analisis de sensibilidad.

## 4. Contexto para la experiencia (Scrums 27 y 46)
Adzuna no entrega experiencia. En la ENOE, el ingreso de los asalariados de Guerrero cambia asi con la edad
(aproximacion de la experiencia) y la escolaridad:

Por edad:
{md(edad)}

Por escolaridad:
{md(esc)}

Grafica: `figures/17_enoe_edad_escolaridad.png`.
Lectura: entre los asalariados de tiempo completo de Guerrero, el ingreso mediano cambia poco con la edad
(de ${edad['mediana_anual'].min():,.0f} a ${edad['mediana_anual'].max():,.0f}) y la educacion superior se asocia con un ingreso
{esc['mediana_anual'].iloc[-1] / esc['mediana_anual'].iloc[0] - 1:+.0%} mayor que hasta primaria. Es decir, en el mercado de Guerrero la
experiencia (aproximada por la edad) pesa poco en el ingreso mediano, y lo que mas lo distingue es el tipo de
ocupacion (seccion 2), lo cual es consistente con que el modelo se apoye mas en el nivel y el area del puesto.
"""
(REPORTS / "log_enoe.md").write_text(texto, encoding="utf-8")
print(texto)
