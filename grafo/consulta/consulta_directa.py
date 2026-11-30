"""
Consulta SPARQL montada directamente a partir del análisis de la pregunta, sin
LLM, para las formas de pregunta más comunes: contar, qué grupo más, desglose
por grupo, qué año más, la última vez, listar, "¿se ha hablado alguna vez
de...?", "¿qué se dijo/opinó sobre...?" y cómo votaron los grupos.

Las consultas que escribe el LLM fallan sobre todo por condiciones unidas con
OR, LIMIT dentro de un recuento o relaciones inventadas. El análisis ya extrae
el tema, el asunto, el grupo, los años, el resultado y los meses, así que con
eso la consulta se compone de piezas fijas y comprobadas. Si la pregunta pide
algo que estas piezas no saben expresar (personas, porcentajes, "por qué", dos
preguntas en una...), se devuelve None y responden las plantillas o el LLM.
"""
import re

from grafo.consulta.pregunta import _ACCIONES, _norm, _PROPIOS_NEUTROS, Analisis


_RESULTADOS = {"aprobada": "bo:Aprobada, bo:AprobadaConEnmienda", "rechazada": "bo:Rechazada",
               "decae": "bo:Decae", "retirada": "bo:Retirada"}
_GOBIERNO = "br:grupo_equipo_de_gobierno, br:grupo_eaj_pnv, br:grupo_pse_ee, br:grupo_desconocido"

# lo que estas piezas no saben expresar: se deja al LLM
_NO_SOPORTADO = re.compile(
    r"\bintervin|interven|concejal|alcald|\benmienda|porcentaje|\btasa de aprob|%|\bproporcion|conjunta"
    r"|\bpor que\b|\by cuant|\bmiembros\b|firmad"
    r"|\bno (llegaron|llego|tuvieron|tienen|tiene|han tenido)\b|\bsin (resultado|votacion)")
# votaciones: solo en la forma "votos"
_VOTO = re.compile(r"\bvot(o|a|aron|ado|os|acion|aciones)\b|abstuv|abstenci")

# puntos del orden del día que no son proposiciones (bo:tipoPunto, ver
# construccion/enriquecer.py): preguntas, daciones de cuenta, la aprobación del
# acta anterior, la urgencia... No entran en los recuentos de proposiciones
# ("aprobar por unanimidad el acta de la sesión anterior" no es una proposición
# aprobada por unanimidad)
_NO_PROPOSICION = ("pregunta", "dacion_cuenta", "tramite", "debate_estado_ciudad", "informe_iniciativa")
_FILTRO_PROPOSICION = ("  FILTER NOT EXISTS { ?p bo:tipoPunto ?_tp . FILTER(?_tp IN ("
                       + ", ".join(f'"{t}"' for t in _NO_PROPOSICION) + ")) }\n")


# Formas sobre las intervenciones (bo:Intervencion): quién habló, cuántas veces
_FORMAS_INTERV = ("ranking_orador", "ranking_grupo_interv", "conteo_interv")


def forma(q: str) -> str:
    # "¿quién/qué concejal habló más sobre X?", "¿qué grupo intervino más...?", "¿cuántas veces habló X...?"
    if re.search(r"\b(que|cual) (grupo|partido)s?\b.*\b(habl|interv)\w*\b.*\bmas\b|\b(grupo|partido)s? que mas (habl|interv)", q):
        return "ranking_grupo_interv"
    if re.search(r"\b(quien(es)?|que concejal\w*|que orador\w*|que persona)\b.*\b(habl|interv)\w*\b.*\bmas\b|\bquien mas (habl|interv)", q):
        return "ranking_orador"
    if re.search(r"\bcuant\w+ (veces|intervenciones)\b.*\b(interv|habl)|\bcuant\w+ intervenciones\b", q):
        return "conteo_interv"
    # "¿cuántos plenos (ordinarios) hubo en 2016?": sesiones, no proposiciones
    if re.search(r"^\W*cuant[oa]s\s+(plenos|sesiones)\b", q):
        return "plenos"
    # recuento del voto de cada grupo: "¿qué grupos votaron en contra de las
    # proposiciones sobre comercio que se rechazaron?", "¿cómo ha votado cada
    # grupo las proposiciones sobre comercio?". La forma "votos" solo enseña las
    # 5 últimas proposiciones, no un recuento
    if _VOTO.search(q) and re.search(
            r"\b(que|cuales?)\s+(grupos?|partidos?)\b.*\b(mas|menos)\b|\bcada (grupo|partido)\b"
            r"|\bque (grupos|partidos) (han |ha )?vot\w*", q):
        return "ranking_voto_grupo"
    if _VOTO.search(q) and re.search(r"\b(que grupos?|que partidos?|quien(es)?|como)\b", q):
        return "votos"
    if re.search(r"\bque (grupo|partido|grupo politico|grupo municipal)s?\b.*\bmas\b", q):
        return "ranking_grupo"
    # "¿qué asociación ha presentado más proposiciones vecinales?"
    if re.search(r"\b(que|cual|cuales) (asociacion|colectivo|entidad|plataforma|organizacion)(es|s)?\b.*\bmas\b", q):
        return "ranking_particular"
    # "¿qué barrio / distrito ha tenido más...?" (bo:enBarrio, bo:enDistrito)
    if re.search(r"\b(que|cual|cuales) (barrio|distrito)s?\b.*\bmas\b", q):
        return "ranking_distrito" if re.search(r"\bdistritos?\b", q) else "ranking_barrio"
    # "¿cuál ha sido el pleno con más proposiciones?"
    if re.search(r"\b(que|cual) (ha sido |fue |es )?(el )?pleno\b.*\bmas\b|\bpleno con mas\b", q):
        return "ranking_pleno"
    # "¿en qué legislatura se presentaron más...?"
    if re.search(r"\b(en )?(que|cual) (legislatura|mandato)\b.*\bmas\b", q):
        return "ranking_legislatura"
    # "¿cuál fue el primer pleno de la legislatura 2023-2027?"
    if re.search(r"\bprimer pleno\b|\bprimera sesion\b", q):
        return "primer_pleno"
    if re.search(r"\b(cada grupo|por grupos?|cada partido|por partidos?)\b", q):
        return "desglose_grupo"
    if re.search(r"\b(en )?que ano\b.*\bmas\b|\bcual (fue|ha sido) el ano\b.*\bmas\b|\bque ano tuvo\b", q):
        return "ranking_anio"
    # "¿cuántas se aprobaron cada año entre 2015 y 2024?": un total por año, no
    # uno solo
    if re.search(r"\b(cada ano|por anos?|ano a ano|ano por ano)\b", q):
        return "desglose_anio"
    # "¿cuáles son los 10 temas con más proposiciones?"
    if re.search(r"\b(que|cual|cuales) (son |han sido |fueron )?(los |las )?(\d+ |diez |cinco |tres )?"
                 r"(temas|asuntos|materias)\b.*\bmas\b|\btemas mas (debatidos|tratados|frecuentes|habituales)\b", q):
        return "ranking_tema"
    if re.search(r"\bultim[ao]s?\b|\bmas reciente", q) and re.search(r"^\W*(cuando|cual|que)\b", q):
        return "ultima"
    if re.search(r"^\W*cuant[ao]s\b", q):
        return "conteo"
    if re.search(r"^\W*(que|cuales)\s+(son\s+|han sido\s+|fueron\s+)?(las\s+)?(propuestas|mociones|proposiciones|iniciativas)\b", q):
        return "lista"
    # "lista las proposiciones sobre desahucios", "proposiciones sobre el tranvía"
    if re.search(r"^\W*(lista\w*|enumera\w*|muestrame|ensename|dame)\b.*\b(propuestas?|mocion(es)?|proposicion(es)?|iniciativas?)\b", q) \
            or re.search(r"^\W*(todas las )?(propuestas?|mocion(es)?|proposicion(es)?|iniciativas?)\s+(sobre|de|del|acerca|relacionad|presentad)", q):
        return "lista"
    # "¿se ha hablado/debatido alguna vez de...?", "¿hay alguna moción sobre...?"
    if re.search(r"^\W*(se ha|se han|ha habido|hay|han|existe|consta)\b|\balguna vez\b", q):
        return "existe"
    # "¿qué se dijo/opinó/debatió/comentó sobre...?": el grafo no guarda lo que se
    # dijo; se listan las proposiciones sobre el asunto y el narrador lo avisa
    if re.search(r"^\W*que\b.*\b(opin|dijo|dijeron|se dijo|coment|debati|postura|penso)", q):
        return "contenido"
    return ""


# props: lista de URIs, o de (URI, relación) con relación "trata" (título o
# subtemas) o "menciona" (solo entre las entidades mencionadas)
def _bloque_asunto(raices, props) -> str:
    bloque = f"  # asunto (en el título, los subtemas o las menciones): {', '.join(raices)}\n"
    if not props:
        # ninguna proposición: FILTER(false) no filtra nada en rdflib (devuelve
        # todas las proposiciones); 1 = 0 sí
        return bloque + "  FILTER(1 = 0)\n"
    if isinstance(props[0], tuple):
        valores = " ".join(f'(<{p}> "{rel}")' for p, rel in props)
        return bloque + f"  VALUES (?p ?relacion) {{ {valores} }}\n"
    return bloque + f"  VALUES ?p {{ {' '.join(f'<{p}>' for p in props)} }}\n"


def _grupos_votantes(q: str, a: Analisis) -> bool:
    # "¿cómo votó el PP...?", "¿votó el PNV...?": el grupo es quien vota, no quien
    # presenta, salvo que el grupo vaya detrás de "la moción del/presentada por"
    # ("la propuesta de rebajar el IBI" no es "la propuesta del PSE-EE")
    from grafo.consulta.pregunta import _GRUPOS
    if not a.grupos or not re.search(r"\bcomo vot|\bvot\w*\s+(el|la|los)?\s*(grupo\s+)?\w+", q):
        return False
    nombres = "|".join(f"(?:{pat})" for pat, _, _ in _GRUPOS)
    return not re.search(rf"\b(mocion|propuesta|proposicion|iniciativa)\w*\s+(?:del?|presentad\w*(?:\s+por)?)\s+"
                         rf"(?:el\s+|la\s+|los\s+)?(?:grupo\s+(?:municipal\s+)?)?(?:{nombres})", q)


# "¿cómo votó el PP la última proposición de Elkarrekin?": un grupo presenta y otro vota.
# Devuelve (uris de quien presenta, uris de quienes votan), o None si no hay un único
# grupo detrás de "la proposición del/presentada por"
def _roles_votos(q: str, a: Analisis):
    from grafo.consulta.pregunta import _GRUPOS
    # solo sin tema ni asunto ("la última proposición de X"): con asunto, el filtro por menciones
    # del debate traería proposiciones que solo nombran el asunto
    if len(a.grupos) < 2 or a.temas or a.asunto or a.asunto_raices or a.asunto_temas \
            or not re.search(r"\bcomo vot|\bvot\w*\s+(el|la|los)?\s*(grupo\s+)?\w+", q):
        return None
    patrones = {nombre: pat for pat, _, nombre in _GRUPOS}
    presentan = [(uris, n) for uris, n in a.grupos if n in patrones and re.search(
        rf"\b(mocion|propuesta|proposicion|iniciativa)\w*\s+(?:del?|presentad\w*(?:\s+por)?)\s+"
        rf"(?:el\s+|la\s+|los\s+)?(?:grupo\s+(?:municipal\s+)?)?(?:{patrones[n]})", q)]
    if len(presentan) != 1:
        return None
    votan = [(uris, n) for uris, n in a.grupos if (uris, n) != presentan[0]]
    return sorted(set(presentan[0][0])), sorted({u for uris, _ in votan for u in uris})


# una legislatura: de su pleno de constitución al de la siguiente
def _filtro_fechas(a: Analisis) -> str:
    out = f'  FILTER(?d >= "{a.desde_fecha}"^^xsd:date)\n' if a.desde_fecha else ""
    return out + (f'  FILTER(?d < "{a.hasta_fecha}"^^xsd:date)\n' if a.hasta_fecha else "")


# Sesiones del Pleno: cada acta (PDF) es una sesión, ordinaria o extraordinaria
# (bo:Pleno, uno por acta, con su tipo de sesión: también las sesiones sin
# proposiciones; construccion/enriquecer.py).
def _consulta_plenos(q: str, a: Analisis):
    otras = [w for w in a.asunto if not re.match(r"ordinari|extraordinari|sesion|celebr", w)]
    if a.temas or otras or a.grupos:
        return None
    cuerpo = "  ?s a bo:Pleno ; bo:actaPdf ?pdf ; bo:fechaSesion ?d ; bo:tipoSesion ?tipo .\n"
    if a.anios:
        cuerpo += f"  ?s bo:anio ?anio . FILTER(?anio >= {a.anios[0]} && ?anio <= {a.anios[1]})\n"
    cuerpo += _filtro_fechas(a)
    if a.meses:
        cuerpo += f"  ?s bo:mesSesion ?mes . FILTER(?mes IN ({', '.join(str(m) for m in a.meses)}))\n"
    if re.search(r"\bextraordinari", q):
        cuerpo += '  FILTER(?tipo = "extraordinaria")\n'
    elif re.search(r"\bordinari", q):
        cuerpo += '  FILTER(?tipo = "ordinaria")\n'
    return f"SELECT ?tipo (COUNT(DISTINCT ?pdf) AS ?plenos) WHERE {{\n{cuerpo}}} GROUP BY ?tipo"


# El primer pleno de un periodo (una legislatura, un año) y los puntos que se
# trataron en él; una sesión sin proposiciones (la de constitución) sale igual
def _consulta_primer_pleno(q: str, a: Analisis):
    if a.temas or a.asunto or a.grupos:
        return None
    cuerpo = "    ?s a bo:Pleno ; bo:fechaSesion ?d ; bo:tipoSesion ?tipo .\n"
    if a.anios:
        cuerpo += f"    ?s bo:anio ?anio . FILTER(?anio >= {a.anios[0]} && ?anio <= {a.anios[1]})\n"
    cuerpo += _filtro_fechas(a).replace("  FILTER", "    FILTER")
    return ("SELECT ?fecha ?tipo ?titulo ?resumen WHERE {\n"
            f"  {{ SELECT ?s ?d ?tipo WHERE {{\n{cuerpo}  }} ORDER BY ?d LIMIT 1 }}\n"
            "  ?s rdfs:label ?fecha .\n"
            "  OPTIONAL { ?p bo:enPleno ?s ; bo:tituloTopic ?titulo . OPTIONAL { ?p bo:resumen ?resumen } }\n"
            "} ORDER BY ?titulo")


# Consulta para la pregunta, o None si no se puede montar con seguridad.
# props_asunto: proposiciones del asunto; criterio: texto que explica al
# narrador cómo se han elegido si no se pudieron exigir todas las palabras.
# URIs de los grupos que nombra la pregunta, sin repetir y en orden fijo
def _uris_grupos(a: Analisis) -> list:
    return sorted({u for us, _ in a.grupos for u in us})


def consulta_directa(pregunta: str, a: Analisis, props_asunto=None, criterio: str = "", listado: bool = False):
    q = _norm(pregunta)
    f = forma(q)
    # "¿qué se aprobó/debatió en el pleno del 15 de agosto de 2016?": lo de ese día
    if not f and a.fecha:
        f = "lista"
    # "¿cuánto dinero / por qué importe...?": los puntos del asunto con importe
    # en el título (subvenciones, créditos); sin asunto no se sabe de qué importe
    if a.importe:
        if not (a.asunto_raices or a.asunto_temas or a.temas):
            return None
        f = "importe"
    if not f or a.fuera_de_alcance or a.compara_anios or a.anio_ahora or (
            _NO_SOPORTADO.search(q) and f not in _FORMAS_INTERV):
        return None
    if f == "plenos":
        return _consulta_plenos(q, a)
    if f == "primer_pleno":
        return _consulta_primer_pleno(q, a)
    if f not in ("votos", "ranking_voto_grupo") and _VOTO.search(q):
        return None
    if len(a.temas) > 1:
        return None
    # un nombre propio que no se ha reconocido como tema, grupo ni asunto
    # (una persona, un lugar sin "sobre") dejaría la consulta sin su filtro
    cubierto = _norm(" ".join(a.asunto) + " " + " ".join(e for _, e in a.temas + a.temas_absorbidos) + " " +
                     " ".join(n.lower() for _, n in a.grupos))
    # ("el Plan contra la soledad": "Plan" va en mayúscula pero es una palabra de acción)
    for w in a.nombres_propios:
        if w not in _PROPIOS_NEUTROS and w not in _ACCIONES and w[:5] not in cubierto and len(w) >= 4:
            return None
    if a.asunto and not a.asunto_raices:
        return None
    if f in ("ranking_grupo", "desglose_grupo") and a.grupos:
        return None
    # ranking de temas dentro de un tema ("subtemas de vivienda"): al LLM
    if f == "ranking_tema" and (a.temas or a.asunto_raices or a.asunto_temas):
        return None
    # sin tema ni asunto, "existe", "contenido" y "votos" no tienen de qué tratar
    roles = _roles_votos(q, a) if f == "votos" else None
    # el recuento de votos de todo el Pleno pasa de 20 s: solo con un tema o un asunto
    if f == "ranking_voto_grupo" and not (a.temas or a.asunto_raices or a.asunto_temas):
        return None
    if f in ("existe", "contenido", "votos") and not a.temas and not a.asunto_raices and not a.asunto_temas \
            and not roles:
        return None
    # en "¿qué opinó/votó el PP...?" el grupo es quien habla o vota, no quien presenta
    votantes = (f == "votos" and _grupos_votantes(q, a)) or f == "contenido" or f in _FORMAS_INTERV

    cuerpo = "  ?p a bo:Proposicion ; bo:fechaISO ?d ; bo:fecha ?fecha .\n" + _FILTRO_PROPOSICION
    if a.ciudadana or f == "ranking_particular":
        cuerpo += '  ?p bo:tipoPunto "proposicion_ciudadana" .\n'
    if a.temas:
        cuerpo += f"  ?p bo:trataTemaAmplio br:{a.temas[0][0]} .\n"
    if a.asunto_raices or a.asunto_temas:
        if props_asunto is None:
            return None
        cuerpo += _bloque_asunto(a.asunto_raices + [f"tema {t}" for t in a.asunto_temas], props_asunto)
    if criterio:
        cuerpo += f'  BIND("{criterio}" AS ?criterio)\n'
    if roles:
        cuerpo += f"  ?p bo:presentadaPor ?gf . VALUES ?gf {{ {' '.join('br:' + u for u in roles[0])} }}\n"
    elif a.grupos and not votantes:
        uris = _uris_grupos(a)
        cuerpo += f"  ?p bo:presentadaPor ?gf . VALUES ?gf {{ {' '.join('br:' + u for u in uris)} }}\n"
    if a.oposicion:
        cuerpo += f"  ?p bo:presentadaPor ?go . FILTER(?go NOT IN ({_GOBIERNO}))\n"
    if a.anios:
        ini, fin = a.anios
        cuerpo += f"  ?p bo:anio ?anio . FILTER(?anio >= {ini} && ?anio <= {fin})\n"
    cuerpo += _filtro_fechas(a)
    if a.fecha:
        cuerpo += f'  FILTER(?d = "{a.fecha}"^^xsd:date)\n'
    if a.meses:
        cuerpo += f"  ?p bo:mes ?mes . FILTER(?mes IN ({', '.join(str(m) for m in a.meses)}))\n"
    if a.resultado:
        cuerpo += f"  ?p bo:tieneResultado ?r . FILTER(?r IN ({_RESULTADOS[a.resultado]}))\n"
    if a.unanimidad:
        # con voto por grupo registrado y sin ningún grupo en contra ni abstenido
        cuerpo += ("  FILTER EXISTS { ?p bo:votoAFavorDe ?_gv }\n"
                   "  FILTER NOT EXISTS { ?p bo:votoEnContraDe ?_gc }\n"
                   "  FILTER NOT EXISTS { ?p bo:seAbstuvo ?_ga }\n")
    crit = " ?criterio" if criterio else ""

    if f == "conteo":
        return f"SELECT (COUNT(DISTINCT ?p) AS ?n){crit} WHERE {{\n{cuerpo}}}" + (" GROUP BY ?criterio" if crit else "")
    if f in ("ranking_grupo", "desglose_grupo"):
        return (f"SELECT ?grupo (COUNT(DISTINCT ?p) AS ?n){crit} WHERE {{\n" + cuerpo +
                "  ?p bo:presentadaPor ?g . ?g rdfs:label ?grupo . FILTER(?g != br:grupo_desconocido)\n"
                f"}} GROUP BY ?grupo{crit} ORDER BY DESC(?n) LIMIT 20")
    if f == "ranking_particular":
        # quién presenta las proposiciones ciudadanas: asociación o particular
        return (f"SELECT ?presentadaPor (COUNT(DISTINCT ?p) AS ?n){crit} WHERE {{\n" + cuerpo +
                "  ?p bo:presentadaPorParticular ?e . ?e rdfs:label ?presentadaPor .\n"
                f"}} GROUP BY ?presentadaPor{crit} ORDER BY DESC(?n) LIMIT 15")
    if f in ("ranking_barrio", "ranking_distrito"):
        # barrio o distrito que nombra el punto (título, resumen o entidades)
        pred, var = ("bo:enBarrio", "barrio") if f == "ranking_barrio" else ("bo:enDistrito", "distrito")
        return (f"SELECT ?{var} (COUNT(DISTINCT ?p) AS ?n){crit} WHERE {{\n" + cuerpo +
                f"  ?p {pred} ?_lugar . ?_lugar rdfs:label ?{var} .\n"
                f"}} GROUP BY ?{var}{crit} ORDER BY DESC(?n) LIMIT 15")
    if f == "ranking_pleno":
        return (f"SELECT ?pleno ?tipo (COUNT(DISTINCT ?p) AS ?n){crit} WHERE {{\n" + cuerpo +
                "  ?p bo:enPleno ?_s . ?_s rdfs:label ?pleno ; bo:tipoSesion ?tipo .\n"
                f"}} GROUP BY ?pleno ?tipo{crit} ORDER BY DESC(?n) LIMIT 5")
    if f == "ranking_legislatura":
        return (f"SELECT ?legislatura (COUNT(DISTINCT ?p) AS ?n){crit} WHERE {{\n" + cuerpo +
                "  ?p bo:enLegislatura ?_l . ?_l rdfs:label ?legislatura .\n"
                f"}} GROUP BY ?legislatura{crit} ORDER BY DESC(?n) LIMIT 6")
    if f in _FORMAS_INTERV:
        # los grupos de la pregunta son quien habla, no quien presenta el punto
        grupo_orador = ""
        if a.grupos:
            uris = _uris_grupos(a)
            grupo_orador = f"  ?i bo:grupoOrador ?_go . VALUES ?_go {{ {' '.join('br:' + u for u in uris)} }}\n"
        base = cuerpo + "  ?i bo:intervencionEn ?p .\n" + grupo_orador
        # "¿cuántas intervenciones hizo el alcalde...?": quien habla es el alcalde; sin este
        # filtro se contarían las de todos los oradores. La etiqueta del orador es
        # "SR. ALCALDE" o, en euskera, "ALKATE JN."; "ALKATE ORDEA" (teniente de alcalde)
        # no es el alcalde.
        if f == "conteo_interv" and re.search(r"\balcald(?:e|es|ia)\b", q) and not re.search(
                r"\b(sin|excepto|salvo|menos)\b.*\balcald", q):
            base += ('  ?i bo:oradorEtiqueta ?_etq . '
                     'FILTER(REGEX(?_etq, "alcald|alkate jn|alkate jauna", "i"))\n')
        if f == "ranking_orador":
            return (f"SELECT ?orador (COUNT(DISTINCT ?i) AS ?n){crit} WHERE {{\n" + base +
                    "  ?i bo:oradorEtiqueta ?etq . OPTIONAL { ?i bo:orador ?_c . ?_c rdfs:label ?cl }\n"
                    "  BIND(COALESCE(?cl, ?etq) AS ?orador)\n"
                    f"}} GROUP BY ?orador{crit} ORDER BY DESC(?n) LIMIT 15")
        if f == "ranking_grupo_interv":
            return (f"SELECT ?grupo (COUNT(DISTINCT ?i) AS ?n){crit} WHERE {{\n" + base +
                    "  ?i bo:grupoOrador ?g . ?g rdfs:label ?grupo .\n"
                    f"}} GROUP BY ?grupo{crit} ORDER BY DESC(?n) LIMIT 15")
        return f"SELECT (COUNT(DISTINCT ?i) AS ?n){crit} WHERE {{\n{base}}}" + (" GROUP BY ?criterio" if crit else "")
    if f == "contenido":
        # lo que dijeron en los puntos del asunto: resumen y postura de cada intervención
        # (las 8 proposiciones más recientes del asunto)
        filtro = ""
        if a.grupos:
            uris = _uris_grupos(a)
            filtro = f"  ?i bo:grupoOrador ?_go . VALUES ?_go {{ {' '.join('br:' + u for u in uris)} }}\n"
        return (f"SELECT ?p ?fecha ?orador ?grupo ?postura ?resumen{crit} WHERE {{\n"
                f"  {{ SELECT DISTINCT ?p ?d ?fecha{crit} WHERE {{\n{cuerpo}  }} ORDER BY DESC(?d) LIMIT 8 }}\n"
                "  ?i bo:intervencionEn ?p ; bo:resumenIntervencion ?resumen ; bo:posturaIntervencion ?postura ;\n"
                "     bo:ordenIntervencion ?orden .\n" + filtro +
                "  OPTIONAL { ?i bo:oradorEtiqueta ?orador }\n"
                "  OPTIONAL { ?i bo:grupoOrador ?_g . ?_g rdfs:label ?grupo }\n"
                "} ORDER BY DESC(?d) ?p ?orden LIMIT 60")
    if f == "importe":
        return (f"SELECT ?p ?fecha ?titulo ?importe ?beneficiario ?resultado{crit} WHERE {{\n" + cuerpo +
                "  ?p bo:importe ?importe ; bo:tituloTopic ?titulo .\n"
                "  OPTIONAL { ?p bo:beneficiario ?beneficiario }\n"
                "  OPTIONAL { ?p bo:tieneResultado ?r2 . BIND(STRAFTER(STR(?r2), \"#\") AS ?resultado) }\n"
                "} ORDER BY DESC(?d) LIMIT 25")
    if f == "ranking_voto_grupo":
        orden = "?enContra" if re.search(r"en contra", q) else "?abstencion" if re.search(r"abst", q) else "?aFavor"
        # El voto de cada grupo que guarda el grafo es el de la votación que
        # decidió el punto: si la proposición decae, casi siempre es la de la
        # enmienda que la sustituye, no la de la proposición. Solo en las
        # rechazadas y en las aprobadas es seguro el voto a la propia proposición
        nota = "" if a.resultado in ("rechazada", "aprobada") else (
            '  BIND("voto en la votación que decidió cada punto: en las que decaen suele ser la de la enmienda '
            'que las sustituye, no la de la proposición" AS ?nota)\n')
        cols = " ?nota" if nota else ""
        return (f"SELECT ?grupo (SUM(?f) AS ?aFavor) (SUM(?c) AS ?enContra) (SUM(?ab) AS ?abstencion)"
                f" (COUNT(DISTINCT ?p) AS ?proposicionesVotadas){cols}{crit} WHERE {{\n"
                # primero las proposiciones y luego sus votos: en otro orden rdflib tarda más de 20 s
                f"  {{ SELECT DISTINCT ?p{crit} WHERE {{\n{cuerpo}  }} }}\n"
                "  { ?p bo:votoAFavorDe ?g . BIND(1 AS ?f) BIND(0 AS ?c) BIND(0 AS ?ab) }\n"
                "  UNION { ?p bo:votoEnContraDe ?g . BIND(0 AS ?f) BIND(1 AS ?c) BIND(0 AS ?ab) }\n"
                "  UNION { ?p bo:seAbstuvo ?g . BIND(0 AS ?f) BIND(0 AS ?c) BIND(1 AS ?ab) }\n"
                "  ?g rdfs:label ?grupo .\n" + nota +
                f"}} GROUP BY ?grupo{cols}{crit} ORDER BY DESC({orden})")
    if f == "ranking_anio":
        if "?anio" not in cuerpo:
            cuerpo += "  ?p bo:anio ?anio .\n"
        return (f"SELECT ?anio (COUNT(DISTINCT ?p) AS ?n){crit} WHERE {{\n{cuerpo}}} "
                f"GROUP BY ?anio{crit} ORDER BY DESC(?n) LIMIT 10")
    if f == "desglose_anio":
        if "?anio" not in cuerpo:
            cuerpo += "  ?p bo:anio ?anio .\n"
        return (f"SELECT ?anio (COUNT(DISTINCT ?p) AS ?n){crit} WHERE {{\n{cuerpo}}} "
                f"GROUP BY ?anio{crit} ORDER BY ?anio")
    if f == "ranking_tema":
        # solo temas de primer nivel (sin skos:broader) y con el roll-up del
        # razonador: con bo:trataSobre se mezclarían temas y subtemas
        # ("presupuestos y fiscalidad" junto a su subtema "subvenciones")
        m = re.search(r"\b(\d+|diez|cinco|tres) (temas|asuntos|materias)\b", q)
        cifra = m.group(1) if m else "10"
        n = int(cifra) if cifra.isdigit() else {"diez": 10, "cinco": 5, "tres": 3}[cifra]
        # el tema va primero: con el filtro de grupo delante, rdflib tarda más de 20 s
        return (f"SELECT ?tema (COUNT(DISTINCT ?p) AS ?n){crit} WHERE {{\n"
                "  ?t skos:prefLabel ?tema . FILTER NOT EXISTS { ?t skos:broader ?_padre } FILTER(?t != br:t_otros)\n"
                "  ?p bo:trataTemaAmplio ?t .\n" + cuerpo +
                f"}} GROUP BY ?tema{crit} ORDER BY DESC(?n) LIMIT {min(n, 20)}")
    rel = " ?relacion" if "?relacion" in cuerpo else ""
    # en las proposiciones ciudadanas, quién las presenta en vez de "Desconocido"
    extra = ("  OPTIONAL { ?p bo:presentadaPor ?g2 . ?g2 rdfs:label ?grupo0 }\n"
             "  OPTIONAL { ?p bo:presentadaPorParticular ?pp . ?pp rdfs:label ?particular }\n"
             "  BIND(COALESCE(?particular, ?grupo0) AS ?grupo)\n"
             "  OPTIONAL { ?p bo:tieneResultado ?r2 . BIND(STRAFTER(STR(?r2), \"#\") AS ?resultado) }\n")
    if f == "votos":
        # las 5 proposiciones más recientes del asunto y el voto de cada grupo;
        # sin fila de voto = no hay voto por grupo registrado para esa proposición
        sentido = []
        if re.search(r"en contra", q):
            sentido.append('{ ?p bo:votoEnContraDe ?gv . BIND("en contra" AS ?sentido) }')
        if re.search(r"a favor", q):
            sentido.append('{ ?p bo:votoAFavorDe ?gv . BIND("a favor" AS ?sentido) }')
        if re.search(r"abstuv|abstenc", q):
            sentido.append('{ ?p bo:seAbstuvo ?gv . BIND("abstención" AS ?sentido) }')
        if not sentido:
            sentido = ['{ ?p bo:votoAFavorDe ?gv . BIND("a favor" AS ?sentido) }',
                       '{ ?p bo:votoEnContraDe ?gv . BIND("en contra" AS ?sentido) }',
                       '{ ?p bo:seAbstuvo ?gv . BIND("abstención" AS ?sentido) }']
        filtro_votante = ""
        if votantes or roles:
            uris = roles[1] if roles else _uris_grupos(a)
            filtro_votante = f" FILTER(?gv IN ({', '.join('br:' + u for u in uris)}))"
        # "la última proposición de X": una sola; en un mismo pleno, la de número de punto más alto
        # ("12. PROPUESTA...", "25. PROPOSICIÓN...": el título empieza por el número)
        if roles and a.reciente:
            sub = (f"  {{ SELECT DISTINCT ?p ?d ?fecha{rel}{crit} WHERE {{\n{cuerpo}"
                   '  OPTIONAL { ?p bo:tituloTopic ?_tt . BIND(xsd:integer(STRBEFORE(STR(?_tt), ".")) AS ?num) }\n'
                   "  } ORDER BY DESC(?d) DESC(?num) LIMIT 1 }\n")
        else:
            sub = f"  {{ SELECT DISTINCT ?p ?d ?fecha{rel}{crit} WHERE {{\n{cuerpo}  }} ORDER BY DESC(?d) LIMIT 5 }}\n"
        # el voto del grupo puede estar solo en la votación decisiva (p. ej. la de la enmienda que
        # hace decaer la proposición), no en la proposición: se añade su sentido y su objeto
        decisiva = ""
        if roles:
            decisiva = ("  OPTIONAL { ?p bo:tieneVotacion ?_v . ?_v bo:esDecisiva true ; bo:objetoVotacion ?objetoVotacionDecisiva .\n"
                        '    { ?_v bo:grupoVotaAFavor ?_gd . BIND("a favor" AS ?sentidoDecisiva) }\n'
                        '    UNION { ?_v bo:grupoVotaEnContra ?_gd . BIND("en contra" AS ?sentidoDecisiva) }\n'
                        '    UNION { ?_v bo:grupoSeAbstiene ?_gd . BIND("abstención" AS ?sentidoDecisiva) }\n'
                        f"    FILTER(?_gd IN ({', '.join('br:' + u for u in roles[1])})) }}\n")
        cols = " ?sentidoDecisiva ?objetoVotacionDecisiva" if roles else ""
        return (f"SELECT ?p ?fecha ?grupo ?resultado{rel}{crit} ?votacion ?grupoVoto ?sentido{cols} WHERE {{\n"
                f"{sub}"
                f"{extra}"
                "  OPTIONAL { ?p bo:votacionRegistrada ?votacion }\n"
                f"  OPTIONAL {{ {' UNION '.join(sentido)} ?gv rdfs:label ?grupoVoto .{filtro_votante} }}\n"
                f"{decisiva}"
                "} ORDER BY DESC(?d)")
    # "la última vez": las 3 más recientes que tratan del asunto y las 3 que solo
    # lo mencionan. Con las 5 más recientes a secas podrían salir solo menciones y
    # el narrador concluiría que ninguna proposición trata del asunto
    if f == "ultima" and rel:
        sub = lambda r: (f"  {{ SELECT DISTINCT ?p ?d ?fecha ?relacion{crit} WHERE {{\n{cuerpo}"
                         f"  FILTER(?relacion = \"{r}\") }} ORDER BY DESC(?d) LIMIT 3 }}\n")
        return (f"SELECT DISTINCT ?p ?fecha ?grupo ?resultado ?relacion{crit} WHERE {{\n"
                f"{{\n{sub('trata')}}} UNION {{\n{sub('menciona')}}}\n{extra}}} ORDER BY DESC(?d)")
    if listado and f == "lista":
        # el listado completo de la interfaz (se pagina allí), con un título legible
        titulo = ("  OPTIONAL { ?p bo:resumen ?_res }\n  OPTIONAL { ?p bo:tituloTopic ?_tt }\n"
                  "  BIND(COALESCE(?_res, ?_tt) AS ?titulo)\n")
        return (f"SELECT DISTINCT ?p ?fecha ?grupo ?resultado ?titulo{rel}{crit} WHERE {{\n{cuerpo}{extra}{titulo}}} "
                f"ORDER BY DESC(?d)")
    limite = {"ultima": 5, "existe": 10}.get(f, 40)
    return (f"SELECT DISTINCT ?p ?fecha ?grupo ?resultado{rel}{crit} WHERE {{\n{cuerpo}{extra}}} "
            f"ORDER BY DESC(?d) LIMIT {limite}")
