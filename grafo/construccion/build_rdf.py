"""
Fase 3: construye el grafo RDF con las proposiciones enriquecidas, los
concejales, la ontología y la taxonomía de temas; aplica el enriquecimiento
(enriquecer.py) y el razonador OWL-RL, y escribe datos/grafo/bilbao_reasoned.ttl.

    python -m grafo.construccion.build_rdf
"""
import os
import re
import unicodedata

import owlrl
from rdflib import Graph, Literal, Namespace, RDF, RDFS
from rdflib.namespace import SKOS, XSD

from comun.grupos import canon_grupo, es_grupo_disfrazado, extrae_grupo, extrae_particular, prop_id
from comun.rutas import dato_grafo, GRAFO_TTL, ONTOLOGIA, TEMAS_SKOS
from grafo.construccion.texto_actas import iter_jsonl, load_jsonl


# =============================================================================
# Forma canónica de las entidades
# =============================================================================

# Forma canónica de las entidades que extrae el LLM, para que "Bilbao Kirolak
# S.A.U." y "Bilbao Kirolak" sean el mismo nodo, y descarte de entidades basura.

TIPOS = {
    "persona": "persona", "person": "persona", "concejal": "persona", "concejala": "persona",
    "lugar": "lugar", "place": "lugar", "barrio": "lugar", "calle": "lugar", "equipamiento": "lugar",
    "organizacion": "organizacion", "organización": "organizacion", "organization": "organizacion",
    "empresa": "organizacion", "institucion": "organizacion", "institución": "organizacion",
}

# Sufijos jurídicos y coletillas que no deben crear un nodo distinto, incluida
# la "U" final de "S.A.U."/"S.L.U." (unipersonal): "Bilbao Kirolak S.A.U.",
# "Bilbao Kirolak S.A." y "Bilbao Kirolak" son el mismo nodo.
_SUFIJOS = re.compile(
    r"[,\s]+(?:s\.?\s?a\.?(?:\s?u\.?)?|s\.?\s?l\.?(?:\s?u\.?)?|s\.?\s?coop\.?|s\.?\s?c\.?|oal|o\.?a\.?l\.?|"
    r"a\.?i\.?e\.?|ute|sociedad an[oó]nima|sociedad limitada|fundaz?i?oa?|fundaci[oó]n)\.?$",
    re.I)

# Basura conocida / demasiado genérica para ser una entidad útil.
_STOP_ENT = {
    "ayuntamiento", "ayuntamiento de bilbao", "pleno", "pleno municipal", "corporacion",
    "junta de gobierno", "junta de gobierno local", "gobierno municipal", "equipo de gobierno",
    "comision", "comisiones", "comisiones municipales", "grupo municipal", "grupos municipales",
    "area", "secretaria general del pleno", "alcaldia", "intervencion general",
    "villa de bilbao", "bilbao", "ciudad", "municipio", "estado", "gobierno", "administracion",
    "aita", "ama", "sr", "sra", "don", "dona",
}


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", s).strip()


def es_basura(nombre: str) -> bool:
    n = _norm(nombre).lower().strip(" .,-\"'")
    if len(n) < 4:
        return True
    if not re.search(r"[aeiou]", n):            # sin vocales -> siglas sueltas ("a.t.e")
        return True
    if re.fullmatch(r"[a-z]\.?( ?[a-z]\.?){0,3}", n):  # "a.a", "a. t. e."
        return True
    if n in _STOP_ENT:
        return True
    if re.fullmatch(r"(?:el |la |los |las )?(?:se[nñ]or[ae]?s?|conceja?l[ae]?s?|grupos?|"
                    r"[aá]reas?|servicios?|planes?|proyectos?)", n):
        return True
    return False


# slug estable: minúsculas, sin acentos, sin sufijo jurídico, sin signos
def clave_entidad(nombre: str) -> str:
    n = _norm(nombre).lower().strip(" .,-\"'")
    prev = None
    while prev != n:                            # quitar sufijos apilados ("..., S.A.")
        prev = n
        n = _SUFIJOS.sub("", n).strip(" .,-")
    n = re.sub(r"[^a-z0-9]+", "_", n).strip("_")
    return n[:60]


_TRATO_PERSONA = re.compile(r"^(?:el |la )?(?:sr\.?|sra\.?|d\.?|d[nñ]a\.?|don|do[nñ]a|se[nñ]or[ae]?)\s", re.I)


# devuelve (etiqueta_mostrada, tipo_norm, clave) o None si es basura
def canon_entidad(nombre: str, tipo: str):
    nombre = _norm(nombre)
    if es_basura(nombre):
        return None
    tipo_n = TIPOS.get((tipo or "").lower().strip(), "entidad")
    # Persona con tratamiento ("Sr. Rodrigo") o de una sola palabra ("Basagoiti"):
    # casi siempre es un concejal que interviene en el debate -> se descarta como
    # entidad "mencionada" (esa relación la lleva bo:intervino).
    if tipo_n == "persona":
        limpio = _TRATO_PERSONA.sub("", nombre).strip()
        if len(limpio.split()) < 2:
            return None
    clave = clave_entidad(nombre)
    if not clave or len(clave) < 3:
        return None
    return nombre, tipo_n, clave


# =============================================================================
# Construcción del grafo
# =============================================================================

ENRICHED = dato_grafo("proposals_enriched.jsonl")
ENRICHED_EXTRA = dato_grafo("proposals_enriched_extra.jsonl")
CONCEJALES = dato_grafo("concejales.jsonl")
PERSONAL_TEC = dato_grafo("personal_tecnico.jsonl")
ONTOLOGY = ONTOLOGIA
THEMES = TEMAS_SKOS
OUT = GRAFO_TTL

BO = Namespace("http://bilbao.tfg/ontology#")
BR = Namespace("http://bilbao.tfg/resource/")

# Valores válidos de bo:resultadoEnmienda (ver ontology.ttl). Además de los 4
# que pide el prompt de build_graph.py::EXTRACT_PROMPT se admite "retirada":
# una enmienda, igual que una proposición, puede retirarse antes de votarse.
_RESULTADO_ENMIENDA_VALIDOS = {
    "aceptada_por_proponente", "aprobada_en_votacion",
    "rechazada_en_votacion", "sin_votar", "retirada",
}
# Valores fuera de vocabulario que ha inventado el LLM, resueltos a mano contra
# el acta. "rechazada_en_proponente" (23-02-2017, enmienda del EQUIPO DE
# GOBIERNO a la proposición de EH BILDU sobre cooperativas de vivienda, pág. 172):
# el acta dice "se acepta la enmienda de modificación del EQUIPO DE GOBIERNO"
# tras votación nominal (21 a favor, 7 en contra), así que es aprobada_en_votacion.
_RESULTADO_ENMIENDA_NORM = {
    "rechazada_en_proponente": "aprobada_en_votacion",
}


def normaliza_resultado_enmienda(valor):
    v = (valor or "").strip().lower().replace(" ", "_")
    v = _RESULTADO_ENMIENDA_NORM.get(v, v)
    return v if v in _RESULTADO_ENMIENDA_VALIDOS else None


RESULTADO_IND = {
    "aprobada": BO.Aprobada, "rechazada": BO.Rechazada, "decae": BO.Decae,
    "retirada": BO.Retirada, "aprobada con enmienda": BO.AprobadaConEnmienda,
    "sin resultado": BO.SinResultado,
}
# Variantes de resultados (codificación rota, euskera, erratas, sinónimos) → valor canónico
_RESULTADO_NORM = {
    "desestimada": "rechazada",
    "desestimacion": "rechazada",
    "desestimació": "rechazada",
    "desestimación": "rechazada",
    "desestimada con enmienda": "rechazada",
    "inadmitida a tramite": "rechazada",
    "inadmitida a trámite": "rechazada",
    "estimada": "aprobada con enmienda",
    "estimacion parcial": "aprobada con enmienda",
    "estimación parcial": "aprobada con enmienda",
    "estimada parcialmente": "aprobada con enmienda",
    "aprobada inicialmente": "aprobada",
    "aprobada inicialmente con condiciones": "aprobada con enmienda",
    "aprobada con enmiendas": "aprobada con enmienda",
    "aprobadada con enmienda": "aprobada con enmienda",
    "decayó": "decae",
    "decay": "decae",
    "onestea": "aprobada",  # euskera: aceptar/aprobar
    "onartu": "aprobada",  # euskera: aprobado
    "ez onartua": "rechazada",  # euskera: no aprobado
    "bozkatu": "sin resultado",  # euskera: votar (indeterminado)
    "proponer": "sin resultado",
    "abstención": "sin resultado",
    "abstencion": "sin resultado",
}
ENTIDAD_CLS = {"persona": BO.Persona, "lugar": BO.Lugar, "organizacion": BO.Organizacion}


def normaliza_resultado(r: str) -> str:
    r2 = unicodedata.normalize("NFKD", (r or "").lower().strip()).encode("ascii", "ignore").decode()
    r2 = re.sub(r"\s+", " ", r2).strip()
    # Busca primero el valor exacto normalizado
    for k, v in _RESULTADO_NORM.items():
        k2 = unicodedata.normalize("NFKD", k).encode("ascii", "ignore").decode()
        if r2 == k2 or r2.startswith(k2):
            return v
    # Fallback a los canónicos directos
    if r2 in RESULTADO_IND:
        return r2
    return "sin resultado"


# Patrones deterministas sobre vote_result (texto extraído por regex de
# vectorial/indexado.py, más fiable que la clasificación libre del LLM de
# enriquecimiento) para el desenlace de LA PROPOSICIÓN en sí — nunca el de
# una enmienda ("se rechaza LA ENMIENDA..." no dispara nada aquí, a propósito.
_RE_RECHAZADA_PROP = re.compile(
    r"(?:queda|resulta)\s+rechazad[ao]\s+la\s+proposici[oó]n|se\s+rechaza\s+la\s+proposici[oó]n",
    re.IGNORECASE,
)
# "se acepta/aprueba" y también "queda aprobada", la frase habitual del acta
# ("queda aprobada la proposición formulada por el Gobierno Municipal...")
_RE_APROBADA_PROP = re.compile(
    r"(?:se\s+(?:acepta|aprueba)|queda\s+aprobada)\s+la\s+proposici[oó]n(?!.*enmienda)", re.IGNORECASE
)
# \bdecaen?\b: "decae" y también "decaen", cuando varias enmiendas o la
# proposición decaen en la misma frase ("...decaen tanto la enmienda de
# UDALBERRI... como la proposición presentada por el Grupo Municipal PARTIDO
# POPULAR"); el LLM suele clasificar estos casos como "aprobada con enmienda".
_RE_DECAE_PROP = re.compile(r"\bdecaen?\b", re.IGNORECASE)
# "Queda retirada la (precedente) proposición/Moción...": desenlace frecuente
# en el corpus. Se comprueba antes que _RE_DECAE_PROP porque el mismo
# vote_result puede decir las dos cosas ("Queda retirada la proposición n.º
# 23... por lo que decae también la enmienda..."): la proposición queda
# retirada y lo que decae es la enmienda.
_RE_RETIRADA_PROP = re.compile(
    r"queda\s+retirad[ao]\s+la\s+(?:precedente\s+)?(?:proposici[oó]n|moci[oó]n)", re.IGNORECASE
)


# usa vote_result cuando indica el desenlace sin ambigüedad, en vez de la clasificación del LLM.
# "retirada" y "decae" se comprueban primero y aunque el LLM haya dado un resultado:
# son las frases más inequívocas del acta, y el LLM clasifica a menudo "se aprueba la
# enmienda..., por lo que decae la proposición" como "aprobada con enmienda" o "rechazada"
# (ver memoria/decisiones_tecnicas.md §4.5).
def resultado_cruzado(vote_result: str, resultado_llm: str) -> str:
    if not vote_result:
        return resultado_llm
    if _RE_RETIRADA_PROP.search(vote_result):
        return "retirada"
    if _RE_DECAE_PROP.search(vote_result):
        return "decae"
    if _RE_RECHAZADA_PROP.search(vote_result):
        return "rechazada"
    if _RE_APROBADA_PROP.search(vote_result):
        if resultado_llm in (None, "", "sin resultado", "rechazada", "decae", "retirada"):
            return "aprobada"
        return resultado_llm
    return resultado_llm


def slug(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-zA-Z0-9]+", "_", s.lower()).strip("_")
    return s[:60] or "x"


# normaliza un label para matching: sin acentos, minúsculas, espacios colapsados
def norm_label(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", s.lower()).strip()


# label normalizado -> URI del concepto SKOS canónico (temas y subtemas)
def canon_theme_map(g: Graph) -> dict:
    m = {}
    for pred in (SKOS.prefLabel, SKOS.altLabel):
        for c, _, lab in g.triples((None, pred, None)):
            if (c, RDF.type, BO.Tema) in g:
                m.setdefault(norm_label(str(lab)), c)
    return m


# busca el concepto canónico para un subtema libre del LLM
def find_canonical(t_clean: str, canon: dict):
    if t_clean in canon:
        return canon[t_clean]
    mejor_label, mejor_uri = None, None
    for label, uri in canon.items():
        if len(label) >= 5 and label in t_clean:
            if mejor_label is None or len(label) > len(mejor_label):
                mejor_label, mejor_uri = label, uri
    return mejor_uri


def _fecha_key(f):
    d = (f or "").split("-")
    return (int(d[2]), int(d[1]), int(d[0])) if len(d) == 3 and all(x.isdigit() for x in d) else (0, 0, 0)


# crea los nodos :Concejal (+ bo:perteneceA, + bo:esAlcalde) y devuelve
# (idx apellido->candidatos, alcaldes, nombre completo normalizado->URI).
# El tercer índice sirve para que una "entidad mencionada" (extraída por el
# LLM del contenido de la proposición) que es un concejal o técnico reutilice
# su nodo, con su grupo, votos e intervenciones, en lugar de crear un nodo
# `ent_` desconectado.
def cargar_concejales(g):
    idx, alcaldes, nombres_completos = {}, [], {}
    if not os.path.exists(CONCEJALES):
        print("[!] no hay concejales.jsonl -> sin capa de concejales "
              "(ejecuta antes: python -m grafo.construccion.extraer concejales)")
        return idx, alcaldes, nombres_completos
    n = 0
    for c in iter_jsonl(CONCEJALES):
        uri = BR[f"concejal_{slug(c['nombre'])}"]
        g.add((uri, RDF.type, BO.Concejal))
        g.add((uri, RDFS.label, Literal(c["nombre"])))
        nombres_completos[norm_label(c["nombre"])] = uri
        grupo = canon_grupo(c.get("grupo", "Desconocido"))
        if grupo != "Desconocido":
            gr = BR[f"grupo_{slug(grupo)}"]
            g.add((gr, RDF.type, BO.Grupo)); g.add((gr, RDFS.label, Literal(grupo)))
            g.add((uri, BO.perteneceA, gr))
        d0, d1 = _fecha_key(c.get("desde")), _fecha_key(c.get("hasta"))
        if c.get("es_alcalde"):
            g.add((uri, BO.esAlcalde, Literal(True, datatype=XSD.boolean)))
            alcaldes.append((uri, d0, d1))
        for ape in c.get("apellidos", []):
            idx.setdefault(norm_label(ape).upper(), []).append((uri, d0, d1, grupo))
        n += 1
    # Personal técnico (Secretario General, Interventor): nodos aparte, NO entran
    # en el índice de oradores (no debaten políticamente).
    t = 0
    if os.path.exists(PERSONAL_TEC):
        for c in iter_jsonl(PERSONAL_TEC):
            uri = BR[f"tecnico_{slug(c['nombre'])}"]
            g.add((uri, RDF.type, BO.PersonalTecnico))
            g.add((uri, RDFS.label, Literal(c["nombre"])))
            nombres_completos[norm_label(c["nombre"])] = uri
            if c.get("cargo"):
                g.add((uri, BO.cargoTecnico, Literal(c["cargo"])))
            t += 1
    print(f"[*] {n} concejales cargados ({len(alcaldes)} han sido alcalde) + {t} personal técnico")
    return idx, alcaldes, nombres_completos


# uri del concejal -> uri de su grupo (o None)
def grupo_de(g, conc_uri):
    return g.value(conc_uri, BO.perteneceA) if conc_uri else None


_ORADOR_ALCALDE = re.compile(r"^(?:sr\.?\s*|sra\.?\s*)?(?:alcalde|alcaldesa|presidente|presidenta)$", re.I)

# Alcaldes de Bilbao en el rango de datos, con su periodo EXACTO (curado a mano:
# solo son 3, y la detección automática confunde "Alcalde" con "Teniente de
# Alcalde en funciones"). Se usa para resolver el orador "ALCALDE".
_ALCALDES = [
    ("Inaki Azkuna Urreta",      (2007, 6, 1),  (2014, 1, 20)),   # fallece en el cargo
    ("Ibon Areso Mendiguren",    (2014, 1, 21), (2015, 6, 13)),   # interino
    ("Juan Maria Aburto Rique",  (2015, 6, 13), (2099, 1, 1)),
]


# Limitación conocida: hay apellidos que comparten a la vez dos concejales del
# mismo grupo, y ni la fecha ni el grupo los distinguen. Cuando son de género
# distinto, el "SR."/"SRA." del acta al hablar bastaría, pero `speaker_regex` en
# vectorial/indexado.py no lo guarda y concejales.jsonl no tiene el género.
# apellido (del speaker_regex) + fecha -> URI del concejal en ese mandato
def resolver_concejal(idx, alcaldes, apellido, fecha, grupo_hint=None):
    if not apellido:
        return None
    fk = _fecha_key(fecha)
    if _ORADOR_ALCALDE.match(apellido.strip()):
        for nombre, ini, fin in _ALCALDES:
            if ini <= fk <= fin:
                return BR[f"concejal_{slug(nombre)}"]
        return None
    cands = idx.get(norm_label(apellido).upper(), [])
    if not cands:
        return None
    activos = [c for c in cands if c[1] <= fk <= c[2]] or cands
    if len(activos) > 1 and grupo_hint:
        g2 = canon_grupo(grupo_hint)
        activos = [c for c in activos if c[3] == g2] or activos
    if not activos:
        return None
    # Ambigüedad real: dos concejales distintos activos a la vez con el mismo
    # apellido, y ni la fecha ni el grupo la resuelven (el acta a veces solo
    # escribe "SR. GARCÍA:"). Se omite el dato en lugar de atribuirlo a uno de
    # los dos al azar.
    if len({c[0] for c in activos}) > 1:
        return None
    return activos[0][0]


def parse_votos(vote_text):
    if not vote_text:
        return None, None
    f = re.search(r"a favor:\s*(\d+)", vote_text)
    c = re.search(r"en contra:\s*(\d+)", vote_text)
    return (int(f.group(1)) if f else None), (int(c.group(1)) if c else None)


def build():
    g = Graph()
    g.bind("bo", BO); g.bind("br", BR); g.bind("skos", SKOS)
    g.parse(ONTOLOGY, format="turtle")
    g.parse(THEMES, format="turtle")
    canon = canon_theme_map(g)
    canon_uris = set(canon.values())  # para el chequeo de colisión de slug (ver más abajo)

    recs = load_jsonl(ENRICHED)
    # puntos que la extracción original no recogió (extraer.py):
    # iniciativas vecinales desde 2022, extraordinarias de punto único...
    if os.path.exists(ENRICHED_EXTRA):
        extra = load_jsonl(ENRICHED_EXTRA)
        # solo los puntos que produce la versión actual de extraer.py: el fichero
        # enriquecido conserva los de ejecuciones anteriores (otra página o numeración)
        vigentes = {p["id"] for p in load_jsonl(dato_grafo("proposals_extra.jsonl"))}
        extra = [r for r in extra if r["id"] in vigentes]
        ya = {r["id"] for r in recs}
        recs += [dict(r, _extra=True) for r in extra if r["id"] not in ya]
        print(f"[*] + {len(extra)} puntos de extraer.py (extra)")
    PROPOSALS = dato_grafo("proposals.jsonl")
    textmap = {}
    for ruta in (PROPOSALS, dato_grafo("proposals_extra.jsonl")):
        if os.path.exists(ruta):
            for p in iter_jsonl(ruta):
                textmap[prop_id(p)] = p.get("text", "")
    print(f"[*] {len(recs)} proposiciones enriquecidas")

    conc_idx, alcaldes, conc_nombres = cargar_concejales(g)

    for r in recs:
        pr = BR[f"prop_{r['id']}"]
        g.add((pr, RDF.type, BO.Proposicion))
        if r.get("_extra"):
            # recuperado del texto completo del acta (extraer.py), no del indexador
            g.add((pr, BO.origenExtraccion, Literal("segmentar")))
        # 500 caracteres: el título de un punto casi siempre empieza con la misma
        # fórmula ("PROPOSICIÓN que presenta el Grupo Municipal X, cuya parte
        # dispositiva es del tenor literal siguiente:") y con menos se cortaría antes
        # del asunto, que es lo que buscan los FILTER sobre bo:tituloTopic.
        g.add((pr, BO.tituloTopic, Literal(r["topic"][:500])))
        g.add((pr, BO.fecha, Literal(r["date"])))
        año = (r["date"].split("-")[-1] if r.get("date") else "")
        if año.isdigit():
            g.add((pr, BO.anio, Literal(int(año), datatype=XSD.integer)))
        if r.get("vote_result"):
            g.add((pr, BO.votoTexto, Literal(r["vote_result"][:300])))
            vf, vc = parse_votos(r["vote_result"])
            if vf is not None: g.add((pr, BO.votosFavor, Literal(vf, datatype=XSD.integer)))
            if vc is not None: g.add((pr, BO.votosContra, Literal(vc, datatype=XSD.integer)))

        # Grupo PROPONENTE: extraído del título del punto (más fiable que el metadato).
        grupo = extrae_grupo(r.get("topic", ""), textmap.get(r["id"], ""))
        grupo = canon_grupo(grupo)
        if grupo == "Desconocido" and r.get("grupo") and r["grupo"] != "Desconocido":
            grupo = canon_grupo(r["grupo"])
        gr = BR[f"grupo_{slug(grupo)}"]
        g.add((gr, RDF.type, BO.Grupo)); g.add((gr, RDFS.label, Literal(grupo)))
        g.add((pr, BO.presentadaPor, gr))

        # Sin grupo político: quién la presentó (particular o asociación
        # vecinal/AMPA) en lugar de "Desconocido". Usa canon_entidad(), como
        # las entidades mencionadas, para reutilizar el nodo si esa persona u
        # organización ya aparece en el grafo.
        if grupo == "Desconocido":
            particular = extrae_particular(r.get("topic", ""))
            if particular:
                nom_raw, tipo = particular
                can = canon_entidad(nom_raw, tipo)
                if can:
                    etiqueta, tipo_n, clave = can
                    ent = BR[f"ent_{clave}"]
                    g.add((ent, RDF.type, ENTIDAD_CLS.get(tipo_n, BO.Entidad)))
                    if not g.value(ent, RDFS.label):
                        g.add((ent, RDFS.label, Literal(etiqueta)))
                    g.add((pr, BO.presentadaPorParticular, ent))

        # Pleno
        pl = BR[f"pleno_{slug(r['date'])}"]
        g.add((pl, RDF.type, BO.Pleno)); g.add((pl, RDFS.label, Literal(r["date"])))
        if año.isdigit(): g.add((pl, BO.anio, Literal(int(año), datatype=XSD.integer)))
        g.add((pr, BO.enPleno, pl))

        # Resultado (normalizado para corregir variantes en euskera, codificación y erratas),
        # con verificación cruzada determinista contra vote_result cuando el LLM
        # se equivoca o no da resultado (ver resultado_cruzado()).
        res_llm = normaliza_resultado(r.get("resultado", ""))
        res_raw = resultado_cruzado(r.get("vote_result", ""), res_llm)
        g.add((pr, BO.tieneResultado, RESULTADO_IND.get(res_raw, BO.SinResultado)))
        g.add((pr, BO.resultadoFuente, Literal(
            "acta" if (res_raw != res_llm or _RE_APROBADA_PROP.search(r.get("vote_result", "") or "")
                       or _RE_RECHAZADA_PROP.search(r.get("vote_result", "") or "")) else "llm")))

        # Tema principal (canónico) + temas libres como subtemas (skos:broader)
        tp = norm_label(r.get("tema_principal") or "otros")
        tp_match = find_canonical(tp, canon)
        if tp_match:
            tp_uri = tp_match
        else:
            tp_uri = BR[f"t_{slug(tp)}"]
            if tp_uri not in canon_uris:
                # Solo crear nodo libre si la URI generada no coincide ya con una
                # canónica (ej: slug("movilidad")="movilidad" → BR["t_movilidad"]
                # = canónica de "movilidad y transporte")
                g.add((tp_uri, RDF.type, BO.Tema)); g.add((tp_uri, SKOS.prefLabel, Literal(tp)))
                g.add((tp_uri, SKOS.broader, canon.get("otros")))
        g.add((pr, BO.trataSobre, tp_uri))

        for t in (r.get("temas") or [])[:4]:
            if not isinstance(t, str) or not t.strip():
                continue
            t_clean = norm_label(t)
            t_match = find_canonical(t_clean, canon)
            if t_match:
                # Tema o SUBTEMA canónico → enlace al nodo compartido, sin crear nodo
                # extra. Si es un subtema (nivel 2 de themes_skos.ttl), el razonador
                # infiere bo:trataTemaAmplio hacia su padre (roll-up temático real).
                if t_match != tp_uri:  # evitar duplicar el tema principal
                    g.add((pr, BO.trataSobre, t_match))
            else:
                # Subtema libre: URI propia de la proposición, para que un mismo slug no
                # acumule varios skos:broader a temas canónicos distintos (inflaría
                # bo:trataTemaAmplio).
                sub = BR[f"t_{r['id']}_{slug(t)}"]
                g.add((sub, RDF.type, BO.Tema))
                g.add((sub, SKOS.prefLabel, Literal(t_clean)))
                g.add((sub, SKOS.broader, tp_uri))
                g.add((pr, BO.trataSobre, sub))

        # Entidades — pasan por canon_entidad (limpia basura, quita sufijos
        # jurídicos, agrupa "Iberdrola"/"Iberdrola SA"). Ver canon_entidad, arriba.
        for e in (r.get("entidades") or [])[:12]:
            if not isinstance(e, dict):
                continue
            nom_raw = (e.get("nombre") or "").strip()
            if not nom_raw or es_grupo_disfrazado(nom_raw):
                continue
            # ¿Es en realidad un concejal o técnico que ya tiene su propio
            # nodo (con grupo, votos, intervenciones)? Se reutiliza esa URI en
            # vez de crear un `ent_` desconectado del resto de sus datos.
            conc_uri = conc_nombres.get(norm_label(nom_raw))
            if conc_uri is not None:
                g.add((pr, BO.menciona, conc_uri))
                continue
            can = canon_entidad(nom_raw, e.get("tipo"))
            if not can:
                continue
            etiqueta, tipo_n, clave = can
            ent = BR[f"ent_{clave}"]
            g.add((ent, RDF.type, ENTIDAD_CLS.get(tipo_n, BO.Entidad)))
            # La primera grafía vista se queda: si no, la misma entidad con
            # distinta caja en distintas actas ("BILBAO EKINTZA" / "Bilbao
            # Ekintza") tendría varias rdfs:label y saldría duplicada en
            # cualquier consulta que agrupe por etiqueta.
            if not g.value(ent, RDFS.label):
                g.add((ent, RDFS.label, Literal(etiqueta)))
            g.add((pr, BO.menciona, ent))

        # ---- CAMPOS RICOS (de la pasada de enriquecimiento LLM) ----
        if r.get("resumen"):
            g.add((pr, BO.resumen, Literal(r["resumen"][:500])))
        if r.get("page_ini"):
            try:
                g.add((pr, BO.pagina, Literal(int(r["page_ini"]), datatype=XSD.integer)))
            except (TypeError, ValueError):
                pass
        if r.get("source"):
            g.add((pr, BO.fuentePdf, Literal(r["source"])))

        # ---- VOTO ----
        # Capa 1 (determinista): si el acta trae la lista nominal y los conteos
        # cuadran, se resuelve apellido -> concejal -> grupo y se emiten los
        # votos NOMINALES + los de grupo derivados. bo:votoFuente = "acta".
        # Capa 2 (fallback): si no hay lista fiable, se usa votos_por_grupo del
        # LLM. bo:votoFuente = "llm".
        VOTO_NOM = {"favor": BO.concejalVotoAFavor, "contra": BO.concejalVotoEnContra, "abstencion": BO.concejalVotoAbstencion}
        VOTO_GRP = {"favor": BO.votoAFavorDe, "contra": BO.votoEnContraDe, "abstencion": BO.seAbstuvo}
        vn = r.get("votos_nominales")
        if isinstance(vn, dict) and vn.get("_cuadra"):
            grupos_sent = {"favor": set(), "contra": set(), "abstencion": set()}
            for sentido in ("favor", "contra", "abstencion"):
                for ape in (vn.get(sentido) or []):
                    cu = resolver_concejal(conc_idx, alcaldes, ape, r.get("date"))
                    if not cu:
                        continue
                    g.add((pr, VOTO_NOM[sentido], cu))
                    gv = grupo_de(g, cu)
                    if gv is not None:
                        grupos_sent[sentido].add(gv)
            for sentido, gvs in grupos_sent.items():
                for gv in gvs:
                    g.add((pr, VOTO_GRP[sentido], gv))
            g.add((pr, BO.votoFuente, Literal("acta")))
        else:
            vpg = r.get("votos_por_grupo") or {}
            emitido = False
            for sentido, pred in VOTO_GRP.items():
                for gnom in (vpg.get(sentido) or []):
                    gc = canon_grupo(gnom)
                    if gc == "Desconocido":
                        continue
                    gv = BR[f"grupo_{slug(gc)}"]
                    g.add((gv, RDF.type, BO.Grupo)); g.add((gv, RDFS.label, Literal(gc)))
                    g.add((pr, pred, gv))
                    emitido = True
            if emitido:
                g.add((pr, BO.votoFuente, Literal("llm")))

        # Enmienda
        enm = r.get("enmienda")
        if isinstance(enm, dict):
            en_uri = BR[f"enmienda_{r['id']}"]
            g.add((en_uri, RDF.type, BO.Enmienda))
            g.add((pr, BO.tieneEnmienda, en_uri))
            if enm.get("resumen"):
                g.add((en_uri, BO.resumenEnmienda, Literal(str(enm["resumen"])[:400])))
            if enm.get("tipo"):
                g.add((en_uri, BO.tipoEnmienda, Literal(str(enm["tipo"])[:40])))
            if enm.get("resultado"):
                valor = normaliza_resultado_enmienda(enm["resultado"])
                if valor:
                    g.add((en_uri, BO.resultadoEnmienda, Literal(valor)))
                else:
                    print(f"[!] {r['id']}: resultadoEnmienda no reconocido, descartado: {enm['resultado']!r}")
            ev = enm.get("votos") or {}
            for k, pred in (("favor", BO.votosFavorEnmienda), ("contra", BO.votosContraEnmienda)):
                try:
                    if ev.get(k) is not None:
                        g.add((en_uri, pred, Literal(int(ev[k]), datatype=XSD.integer)))
                except (TypeError, ValueError):
                    pass
            gc = canon_grupo(enm.get("por", ""))
            if gc != "Desconocido":
                ge = BR[f"grupo_{slug(gc)}"]
                g.add((ge, RDF.type, BO.Grupo)); g.add((ge, RDFS.label, Literal(gc)))
                g.add((en_uri, BO.enmiendaPor, ge))

        # Concejales que intervinieron (oradores) + proponente persona
        for ape in (r.get("oradores") or []):
            cu = resolver_concejal(conc_idx, alcaldes, ape, r.get("date"), grupo_hint=grupo)
            if cu:
                g.add((pr, BO.intervino, cu))
        pp = r.get("proponente_persona")
        if pp:
            # último apellido "grande" del nombre completo del LLM
            token = next((w for w in reversed(norm_label(pp).split()) if len(w) >= 4), None)
            cu = resolver_concejal(conc_idx, alcaldes, token, r.get("date"), grupo_hint=grupo) if token else None
            if cu:
                g.add((pr, BO.proponePersona, cu))

    # copias en euskera, fechas, voto por grupo de las votaciones nominales,
    # un pleno por acta y legislaturas (enriquecer.py)
    from grafo.construccion.enriquecer import enriquecer
    enriquecer(g)

    n_before = len(g)
    print(f"[*] triples antes de razonar: {n_before}")

    # Razonador OWL-RL: materializa subClassOf, subPropertyOf, transitividad y
    # propertyChainAxiom (roll-up temático trataTemaAmplio).
    owlrl.DeductiveClosure(owlrl.OWLRL_Semantics).expand(g)
    n_after = len(g)
    print(f"[*] triples tras razonar:   {n_after}  (+{n_after - n_before} inferidos)")
    from grafo.construccion.enriquecer import limpiar_razonado
    print(f"[*] quitados {limpiar_razonado(g)} triples triviales del razonador (sameAs reflexivo, sujeto literal)")

    g.serialize(destination=OUT, format="turtle")
    print(f"[+] grafo razonado -> {OUT}")


if __name__ == "__main__":
    build()
