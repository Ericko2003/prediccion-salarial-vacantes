"""
variables_derivadas.py

Ingenieria de caracteristicas: deriva variables predictoras adicionales a partir de
columnas que Adzuna SI entrega (titulo_puesto, empresa, fecha_publicacion,
fecha_extraccion). Se usa en preparar_dataset.py y en los scripts de analisis.

Todas las reglas son deterministas (palabras clave en el titulo), no se inventan
valores: si el titulo no menciona algo, la variable queda en su categoria por
defecto ("Base", "Otra area") o en 0.

Nota de codificacion: algunos titulos traen el caracter de reemplazo U+FFFD en lugar
de la letra acentuada (ej. 'Cr�dito'). Por eso los patrones usan '.' en la
posicion de las vocales acentuadas (ej. r'cr.dito').
"""

import re
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REF_ENOE = ROOT / "data" / "processed" / "enoe_ocupacion_estado.csv"

# Grupos de ocupacion de la ENOE (variable c_ocu11c del INEGI)
GRUPOS_ENOE = {
    1: "Profesionales y tecnicos",
    2: "Trabajadores de la educacion",
    3: "Funcionarios y directivos",
    4: "Oficinistas",
    5: "Trabajadores industriales, artesanos y ayudantes",
    6: "Comerciantes",
    7: "Operadores de transporte",
    8: "Trabajadores en servicios personales",
    9: "Trabajadores en proteccion y vigilancia",
    10: "Trabajadores agropecuarios",
}
AREA_A_GRUPO_ENOE = {
    "Educacion": 2,
    "Salud": 1,
    "Logistica y transporte": 7,
    "Ventas y credito": 6,
    "Tienda y atencion al cliente": 6,
    "Mantenimiento y oficios": 5,
    "Administracion y profesional": 4,
    "Tecnologia": 1,
    "Produccion y manufactura": 5,
    "Seguridad": 9,
    "Alimentos y hospitalidad": 8,
    "Otra area": 8,
}


def grupo_enoe(nivel, area):
    """Asigna el grupo de ocupacion de la ENOE (c_ocu11c) segun nivel jerarquico y area."""
    if nivel == "Gerencial":
        return 3
    if area == "Educacion":
        return 2
    if nivel in ("Profesional", "Tecnico"):
        return 1
    return AREA_A_GRUPO_ENOE[area]

# Variables originales de Adzuna con informacion real (Scrum 20)
# Con el dataset nacional la ubicacion entra como estado (32 categorias); la ciudad tiene ~200 valores
# distintos y se conserva solo para el analisis descriptivo.
CATEGORICAS_ORIGINALES = ["industria", "ubicacion_estado", "tipo_empleo"]

# Variables derivadas
CATEGORICAS_DERIVADAS = ["nivel_jerarquico", "area_funcional"]
BINARIAS_DERIVADAS = [
    "menciona_experiencia",
    "es_temporal",
    "menciona_comisiones",
    "requiere_titulo_profesional",
]
NUMERICAS_DERIVADAS = ["n_vacantes_empresa", "dias_publicada", "palabras_titulo"]
# Variable externa (fuente complementaria ENOE/INEGI, ver src/etl/enoe_referencia.py)
EXTERNAS = ["ingreso_ref_enoe"]

DESCRIPCION = {
    "nivel_jerarquico": "Nivel del puesto segun palabras clave del titulo (Gerencial, Supervision, Profesional, Tecnico, Base).",
    "area_funcional": "Area de trabajo segun palabras clave del titulo (ventas/credito, educacion, salud, logistica, etc.).",
    "menciona_experiencia": "1 si el titulo pide experiencia explicitamente.",
    "es_temporal": "1 si el titulo indica empleo temporal / por tiempo definido.",
    "menciona_comisiones": "1 si el titulo menciona comisiones, bonos o sueldo base + comisiones.",
    "requiere_titulo_profesional": "1 si el puesto implica carrera profesional (ingeniero, abogado, medico, contador, etc.).",
    "n_vacantes_empresa": "Numero de vacantes publicadas por la misma empresa en el dataset (indicador de tamano/volumen de contratacion).",
    "dias_publicada": "Dias entre la fecha de publicacion y la fecha de extraccion (antiguedad del anuncio).",
    "palabras_titulo": "Numero de palabras del titulo del puesto (nivel de detalle del anuncio).",
    "ingreso_ref_enoe": "Ingreso anual mediano (ENOE 2026-2T) del grupo de ocupacion del puesto en su estado (nacional si la muestra estatal es menor a 30). Fuente externa.",
}

# Reglas ordenadas: gana la primera que coincide.
REGLAS_NIVEL = [
    ("Gerencial", r"\b(gerente|subgerente|jefe|jefatura|l.der|encargad[oa]|director|manager)"),
    ("Supervision", r"\b(supervisor|coordinador|leader|team lead)"),
    ("Profesional", r"\b(ingenier|abogad|m.dico|profesor|auditor|analista|contador|planeador|generalista|licenciad|desarrollador|developer|programador|qu.mico|arquitect)"),
    ("Tecnico", r"\b(t.cnico|multit.cnico|enfermer|chef|capacitador|operador)"),
]
REGLAS_AREA = [
    ("Educacion", r"\b(profesor|coach|capacitador|maestr)"),
    ("Salud", r"(enfermer|m.dico|salud|hemodi|biom.dico|farmac|qu.mico|laboratorist|dental)"),
    ("Seguridad", r"\b(guardia|vigilan|seguridad privada|custodi|escolta|monitorista)"),
    ("Tecnologia", r"(developer|desarrollador|programador|software|fullstack|frontend|backend|devops|soporte t.cnico|sistemas|datos|\bti\b)"),
    ("Logistica y transporte", r"\b(chofer|log.stic|almac|montacargas|reparto|repartidor|ruta|torton|pipa|trailer|cami.n|tr.fico|rabon|quinta rueda|autotransporte|paqueter|mensajer|preventa|preventista|montacarg|tractocami|carga y descarga|de carga)"),
    ("Alimentos y hospitalidad", r"(panader|cocin|chef|bizcocher|barista|hotel|recamarer|ama de llaves|steward|lavaloza|pizzer|carnicer|tortiller|mesero|restaurante|reposter|barra|empleado general|carnes|cafeter)"),
    ("Ventas y credito", r"(venta|vendedor|asesor|promotor|ejecutiv|cr.dito|financier|cobranza|cobrador|gestor|cartera|recuperador|comercial|key account|telefon|retenci.n|representante|seguros|bancari)"),
    ("Tienda y atencion al cliente", r"(tienda|cajer|mostrador|multifuncional|atenci.n|cliente|demostrador|sucursal|expendio|recepcionista|caja|customer|store)"),
    ("Produccion y manufactura", r"(producci.n|operari|ayudante general|auxiliar general|auxiliar operativo|ensambl|manufactur|calidad|maquil|guillotin|troquel|soldador|costurer|empacador)"),
    ("Mantenimiento y oficios", r"(mantenimiento|t.cnico|mec.nico|instalador|taller|limpieza|aire acondicionado|jardin|electricista|plomer|alba.il|carrocer|pintor|obra|mecanic)"),
    ("Administracion y profesional", r"(recursos humanos|auditor|abogad|ingenier|\bing\b|arquitect|proyectista|marketing|mercadotecnia|reclutador|oficina|operaciones|administrati|contab|contador|compras|n.mina|factur|capturista|asistente|secretari|fraude|legal|jur.dic|analista|finanzas|tesorer|topograf|capacitaci)"),
]
PATRON_EXPERIENCIA = r"(?:experiencia|\bexp\b)"
PATRON_TEMPORAL = r"(?:temporal|incapacidad|\d+\s*mes(?:es)?\b|eventual|por proyecto)"
PATRON_COMISIONES = r"(?:comisi|bono|sueldo base)"
PATRON_PROFESIONAL = r"\b(?:ingenier|abogad|m.dico|contador|licenciad|arquitect|especialidad|auditor)"


def normalizar(texto):
    """Minusculas, sin acentos; el caracter roto U+FFFD se deja como '_'."""
    t = unicodedata.normalize("NFKD", str(texto))
    t = "".join(c for c in t if not unicodedata.combining(c))
    return t.replace("�", "_").lower()


def _clasificar(texto, reglas, defecto):
    for etiqueta, patron in reglas:
        if re.search(patron, texto):
            return etiqueta
    return defecto


def agregar_variables(df):
    """Devuelve una copia de df con las variables derivadas agregadas."""
    df = df.copy()
    titulo = df["titulo_puesto"].map(normalizar)

    df["nivel_jerarquico"] = titulo.map(lambda t: _clasificar(t, REGLAS_NIVEL, "Base"))
    df["area_funcional"] = titulo.map(lambda t: _clasificar(t, REGLAS_AREA, "Otra area"))
    df["menciona_experiencia"] = titulo.str.contains(PATRON_EXPERIENCIA, regex=True).astype(int)
    df["es_temporal"] = titulo.str.contains(PATRON_TEMPORAL, regex=True).astype(int)
    df["menciona_comisiones"] = titulo.str.contains(PATRON_COMISIONES, regex=True).astype(int)
    df["requiere_titulo_profesional"] = titulo.str.contains(PATRON_PROFESIONAL, regex=True).astype(int)

    empresa_norm = df["empresa"].map(normalizar).str.strip()
    df["n_vacantes_empresa"] = empresa_norm.map(empresa_norm.value_counts()).astype(int)
    df["dias_publicada"] = (
        pd.to_datetime(df["fecha_extraccion"]) - pd.to_datetime(df["fecha_publicacion"])
    ).dt.days
    df["palabras_titulo"] = df["titulo_puesto"].str.split().str.len()

    # Fuente externa: grupo de ocupacion ENOE e ingreso de referencia
    df["c_ocu11c"] = [grupo_enoe(n, a) for n, a in zip(df["nivel_jerarquico"], df["area_funcional"])]
    df["grupo_ocupacion_enoe"] = df["c_ocu11c"].map(GRUPOS_ENOE)
    if REF_ENOE.exists():
        ref = pd.read_csv(REF_ENOE).set_index(["estado", "c_ocu11c"])["ingreso_ref_enoe"]
        claves = pd.MultiIndex.from_arrays([df["ubicacion_estado"], df["c_ocu11c"]])
        df["ingreso_ref_enoe"] = ref.reindex(claves).values
    return df
