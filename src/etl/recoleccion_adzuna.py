"""
recoleccion_adzuna.py

Proyecto: Prediccion y Analisis de la Variacion Salarial en Vacantes Laborales (ML)
Actividades del anteproyecto: 11 (recolectar informacion de vacantes), 12 (consolidar) y 13 (revisar cantidad).

Descarga vacantes de los 32 estados de Mexico desde la API publica de Adzuna y las guarda con las mismas
20 columnas del dataset original de Guerrero, mas cuatro columnas nuevas:
  - salario_es_estimado : 1 si Adzuna estimo el salario (salary_is_predicted), 0 si lo publico el empleador
  - descripcion         : fragmento de la descripcion del puesto que entrega la API
  - tipo_contrato       : permanent / contract (si viene)
  - url                 : enlace a la vacante

Credenciales: se leen del archivo `.env` en la raiz del proyecto (esta en .gitignore, nunca se sube):
    ADZUNA_APP_ID=tu_app_id
    ADZUNA_APP_KEY=tu_app_key
Se obtienen gratis en https://developer.adzuna.com/

Limites de la API (plan gratuito): se espera ~2.6 s entre peticiones (menos de 25 por minuto) y se
respeta un maximo de peticiones por corrida (--max-peticiones, 240 por defecto, bajo el limite diario).

Uso (desde la raiz del proyecto):
    python src/etl/recoleccion_adzuna.py                      # 32 estados, hasta 7 paginas de 50 por estado
    python src/etl/recoleccion_adzuna.py --paginas 3          # prueba rapida
    python src/etl/recoleccion_adzuna.py --incluir-sin-salario  # tambien vacantes sin salario

Salida: data/raw/adzuna/vacantes_mexico_adzuna_<AAAA-MM-DD>.csv
        reports/log_recoleccion.md
"""

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "adzuna"
REPORTS = ROOT / "reports"
URL_BASE = "https://api.adzuna.com/v1/api/jobs/mx/search/{pagina}"
PAUSA_S = 2.6
POR_PAGINA = 50

ESTADOS = [
    "Aguascalientes", "Baja California", "Baja California Sur", "Campeche", "Chiapas", "Chihuahua",
    "Ciudad de México", "Coahuila", "Colima", "Durango", "Estado de México", "Guanajuato", "Guerrero",
    "Hidalgo", "Jalisco", "Michoacán", "Morelos", "Nayarit", "Nuevo León", "Oaxaca", "Puebla", "Querétaro",
    "Quintana Roo", "San Luis Potosí", "Sinaloa", "Sonora", "Tabasco", "Tamaulipas", "Tlaxcala", "Veracruz",
    "Yucatán", "Zacatecas",
]
TIPO_EMPLEO = {"full_time": "Tiempo completo", "part_time": "Medio tiempo"}

# Estados cuyo nombre coincide con un municipio de otro estado (Adzuna devolvia, por ejemplo, el municipio
# Guerrero de Chihuahua al buscar "Guerrero"): se consultan por sus ciudades principales.
CONSULTAS_POR_CIUDAD = {
    "Guerrero": ["Acapulco", "Chilpancingo", "Iguala", "Zihuatanejo"],
    "Hidalgo": ["Pachuca", "Tulancingo", "Tula de Allende"],
    "Morelos": ["Cuernavaca", "Cuautla", "Jiutepec"],
    "Sinaloa": ["Culiacán", "Mazatlán", "Los Mochis"],
}
# Nombres largos que usa Adzuna -> nombre corto usado en el proyecto
NOMBRE_ESTADO = {"Coahuila de Zaragoza": "Coahuila", "Michoacán de Ocampo": "Michoacán",
                 "Veracruz de Ignacio de la Llave": "Veracruz", "México": "Estado de México",
                 "Distrito Federal": "Ciudad de México"}


def leer_credenciales():
    env = ROOT / ".env"
    valores = {}
    if env.exists():
        for linea in env.read_text(encoding="utf-8").splitlines():
            if "=" in linea and not linea.strip().startswith("#"):
                k, v = linea.split("=", 1)
                valores[k.strip()] = v.strip().strip('"').strip("'")
    app_id, app_key = valores.get("ADZUNA_APP_ID"), valores.get("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        sys.exit("Faltan credenciales. Crea el archivo .env en la raiz del proyecto con:\n"
                 "  ADZUNA_APP_ID=tu_app_id\n  ADZUNA_APP_KEY=tu_app_key\n"
                 "(se obtienen gratis en https://developer.adzuna.com/)")
    return app_id, app_key


def pedir(pagina, estado, app_id, app_key, solo_con_salario):
    params = {"app_id": app_id, "app_key": app_key, "results_per_page": POR_PAGINA,
              "where": estado, "content-type": "application/json"}
    if solo_con_salario:
        params["salary_min"] = 1  # solo vacantes con salario (publicado o estimado por Adzuna)
    url = URL_BASE.format(pagina=pagina) + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "proyecto-residencias-prediccion-salarial"})
    for intento in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                sys.exit(f"La API rechazo las credenciales (HTTP {e.code}). Revisa ADZUNA_APP_ID y ADZUNA_APP_KEY en .env.")
            if e.code == 429:
                print("  Limite de peticiones alcanzado; se espera 60 s...")
                time.sleep(60)
            else:
                print(f"  HTTP {e.code}; reintento {intento + 1}/3")
                time.sleep(5)
        except urllib.error.URLError as e:
            print(f"  Error de red ({e.reason}); reintento {intento + 1}/3")
            time.sleep(5)
    return None


def limpiar_html(texto):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", str(texto or ""))).strip()


def a_fila(r, estado_consulta, hoy):
    area = (r.get("location") or {}).get("area") or []
    smin, smax = r.get("salary_min"), r.get("salary_max")
    tiene = smin is not None or smax is not None
    smin = smin if smin is not None else smax
    smax = smax if smax is not None else smin
    estimado = str(r.get("salary_is_predicted", "")) == "1"
    return {
        "id_vacante": r.get("id"),
        "fuente": "adzuna",
        "fecha_publicacion": str(r.get("created", ""))[:10],
        "fecha_extraccion": hoy,
        "titulo_puesto": limpiar_html(r.get("title")),
        "empresa": limpiar_html((r.get("company") or {}).get("display_name")) or "No especificado",
        "industria": (r.get("category") or {}).get("label") or "Unknown",
        "ubicacion_estado": NOMBRE_ESTADO.get(area[1], area[1]) if len(area) > 1 else "No especificado",
        "ubicacion_ciudad": area[2] if len(area) > 2 else (area[-1] if area else "No especificado"),
        "modalidad": "No especificado",
        "tipo_empleo": TIPO_EMPLEO.get(r.get("contract_time"), "No especificado"),
        "nivel_puesto": "No especificado",
        "nivel_educativo_requerido": "No especificado",
        "experiencia_requerida_anios": None,
        "salario_min": smin if tiene else None,
        "salario_max": smax if tiene else None,
        "salario_promedio": (smin + smax) / 2 if tiene else None,
        "moneda": "MXN",
        "periodicidad_salario": ("Anual (estimado por Adzuna)" if estimado else "Anual (publicado)") if tiene else "No especificado",
        "tiene_salario_publicado": tiene,
        "salario_es_estimado": int(estimado) if tiene else None,
        "estado_consulta": estado_consulta,
        "descripcion": limpiar_html(r.get("description")),
        "tipo_contrato": r.get("contract_type") or "No especificado",
        "url": r.get("redirect_url"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paginas", type=int, default=7, help="paginas de 50 vacantes por estado (defecto 7)")
    ap.add_argument("--max-peticiones", type=int, default=240, help="tope de peticiones por corrida (defecto 240)")
    ap.add_argument("--incluir-sin-salario", action="store_true", help="incluir vacantes sin salario")
    args = ap.parse_args()

    app_id, app_key = leer_credenciales()
    hoy = date.today().isoformat()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    salida = RAW_DIR / f"vacantes_mexico_adzuna_{hoy}.csv"

    filas, peticiones, resumen, descartadas = [], 0, [], 0
    for estado in ESTADOS:
        total_estado, n_estado = 0, 0
        for consulta in CONSULTAS_POR_CIUDAD.get(estado, [estado]):
            for pagina in range(1, args.paginas + 1):
                if peticiones >= args.max_peticiones:
                    break
                datos = pedir(pagina, consulta, app_id, app_key, not args.incluir_sin_salario)
                peticiones += 1
                time.sleep(PAUSA_S)
                if not datos or not datos.get("results"):
                    break
                if pagina == 1:
                    total_estado += datos.get("count", 0)
                nuevas = [a_fila(r, estado, hoy) for r in datos["results"]]
                # Verificacion: solo se conservan las vacantes que realmente son del estado consultado
                validas = [f for f in nuevas if f["ubicacion_estado"] == estado]
                descartadas += len(nuevas) - len(validas)
                filas.extend(validas)
                n_estado += len(validas)
                if pagina * POR_PAGINA >= datos.get("count", 0):
                    break
        resumen.append((estado, n_estado, total_estado))
        print(f"{estado}: {n_estado} descargadas de {total_estado} disponibles (peticiones: {peticiones})")
        # Guardado parcial para no perder lo descargado si algo falla
        pd.DataFrame(filas).drop_duplicates("id_vacante").to_csv(salida, index=False, encoding="utf-8-sig")
        if peticiones >= args.max_peticiones:
            print(f"Se alcanzo el tope de {args.max_peticiones} peticiones.")
            break

    df = pd.DataFrame(filas)
    n_bruto = len(df)
    df = df.drop_duplicates("id_vacante")
    df.to_csv(salida, index=False, encoding="utf-8-sig")
    con_sal = df["tiene_salario_publicado"].sum()
    est = df.loc[df["tiene_salario_publicado"], "salario_es_estimado"].mean() if con_sal else float("nan")

    tabla = "\n".join(f"| {e} | {n} | {t if t is not None else '-'} |" for e, n, t in resumen)
    texto = f"""# Evidencia de recoleccion de vacantes (Scrums 11-13)

Fecha de extraccion: {hoy}. Fuente: API publica de Adzuna (Mexico), consulta por estado.
Criterio: {'todas las vacantes' if args.incluir_sin_salario else 'solo vacantes con salario (parametro salary_min=1)'};
hasta {args.paginas} paginas de {POR_PAGINA} vacantes por estado; {peticiones} peticiones realizadas.

## Scrum 11-12 - Recolectar y consolidar
- Registros descargados: {n_bruto}; despues de quitar ids repetidos: {len(df)}.
- Descartadas por no pertenecer al estado consultado (municipios homonimos, p. ej. Guerrero, Chihuahua): {descartadas}.
- Guerrero, Hidalgo, Morelos y Sinaloa se consultaron por sus ciudades principales: {'; '.join(f'{e}: {chr(44).join(c)}' for e, c in CONSULTAS_POR_CIUDAD.items())}.
- Archivo: `data/raw/adzuna/{salida.name}` (mismas 20 columnas del dataset de Guerrero + salario_es_estimado,
  estado_consulta, descripcion, tipo_contrato, url).

## Scrum 13 - Revisar la cantidad de registros
- Vacantes con salario: {con_sal} ({con_sal / max(len(df), 1):.0%}).
- De ellas, con salario **estimado por Adzuna**: {est:.0%}; publicado por el empleador: {1 - est:.0%}.

| Estado consultado | Vacantes descargadas | Disponibles en Adzuna |
|---|---|---|
{tabla}
"""
    (REPORTS / "log_recoleccion.md").write_text(texto, encoding="utf-8")
    print(texto)


if __name__ == "__main__":
    main()
