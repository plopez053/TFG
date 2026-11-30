"""Grupos políticos del Pleno: forma canónica de cada grupo a partir de las
variantes con que aparece en las actas, y grupo que presenta una proposición
a partir de su título (en castellano o en euskera)."""
import re

GRUPOS_CANONICOS = {
    "EH BILDU", "PSE-EE", "EAJ-PNV", "PP", "ELKARREKIN BILBAO",
    "GOAZEN BILBAO", "UDALBERRI", "EZKER BATUA-IU", "ARALAR",
    "CIUDADANOS", "VOX", "EQUIPO DE GOBIERNO", "GRUPO MIXTO", "Desconocido",
}


# colapsa las variantes de un nombre de grupo a su forma canónica
def normaliza_grupo(p: str) -> str:
    s = re.sub(r"\s+", " ", (p or "")).upper()
    d = s.replace(" ", "")  # despaciado: tolera cortes de OCR ("BIL DU" -> "BILDU")
    # Ganemos Bilbao es el nombre de la candidatura de 2015; en el Pleno su grupo
    # es Goazen Bilbao
    if "GOAZEN" in d or "GANEMOS" in d:
        return "GOAZEN BILBAO"
    if "ELKARREKIN" in d or "PODEMOS" in d or "EZKERANITZA" in d or "EQUO" in d:
        return "ELKARREKIN BILBAO"
    # UDALBERRI va antes que BILBAO EN COMÚN para no confundirlos
    if "UDALBERRI" in d:
        return "UDALBERRI"
    # "Bilbao en Común" es la coalición anterior a Elkarrekin Bilbao
    if "BILBAOENCOMUN" in d or "BILBAOENCOMÚN" in d or "BILBAOENKUMUN" in d:
        return "ELKARREKIN BILBAO"
    if "BILDU" in d or "EUSKALHERRIA" in d or "EAE-ANV" in d or "EAEANV" in d:
        return "EH BILDU"
    # HB (Herri Batasuna), predecesor de EH BILDU
    if re.search(r"\bHB\b", s) or "HERRIBATASUNA" in d:
        return "EH BILDU"
    if "SOCIALIST" in d or "PSE" in d or "PSOE" in d:
        return "PSE-EE"
    # Euskal Sozialistak, Sozialista Abertzaleak (nombre en euskera de los socialistas).
    # "Abertzaleak" solo no basta: también aparece en "Gazte Abertzaleak" y otros nombres.
    if "SOZIALIST" in d:
        return "PSE-EE"
    if "PNV" in d or "EAJ" in d or "NACIONALIST" in d or "JELTZALE" in d:
        return "EAJ-PNV"
    if "POPULAR" in d or "P.P" in d or re.search(r"\bP\s?P\b", s):
        return "PP"
    if "EZKERBATUA" in d or "IZQUIERDAUNIDA" in d or "BERDEAK" in d or re.search(r"\bI\s?U\b", s):
        return "EZKER BATUA-IU"
    if "ARALAR" in d:
        return "ARALAR"
    if "CIUDADANOS" in d or re.search(r"\bC\s?S\b", s):
        return "CIUDADANOS"
    if "VOX" in d:
        return "VOX"
    # Gobierno/Equipo: "Gorbernu Taldeak" (euskera), "Junta de Gobierno", "Alcaldía"
    if "GOBIERNO" in d or "GOBERNUTAL" in d or "GORBERNU" in d or "ALCALD" in d:
        return "EQUIPO DE GOBIERNO"
    if "MIXTO" in d:
        return "GRUPO MIXTO"
    if not p or p.strip() == "" or p == "Desconocido":
        return "Desconocido"
    return p.strip()[:40]


# forma canónica del grupo, o "Desconocido" si no es uno de los grupos del Pleno
def canon_grupo(grupo: str) -> str:
    g2 = normaliza_grupo(grupo)
    return g2 if g2 in GRUPOS_CANONICOS else "Desconocido"


# Grupo que presenta la proposición, a partir del título o del texto del punto
# ("...que presenta el Grupo Municipal EH BILDU..."). El metadato `party` del
# fragmento es el del orador, no el del grupo proponente.
# Las palabras clave admiten un espacio entre cada letra ("g\s?r\s?u\s?p\s?o")
# porque el OCR parte palabras ("Gru po", "pre senta"); si el patrón no
# encaja, el respaldo por nombre de partido puede coger un grupo mencionado
# de pasada.
_QUE = r"q\s?u\s?e"                          # que
_P = r"p\s?r\s?e\s?s\s?e\s?n\s?t\s?a"       # presenta
_F = r"f\s?o\s?r\s?m\s?u\s?l\s?a"           # formula
_EL = r"(?:e\s?l|l\s?o\s?s)"                # el/los
_GRUPO_RE = re.compile(
    rf"(?:{_QUE}\s+(?:{_P}|{_F})[n]?\s+{_EL}|{_P}d[ao]\s+por\s+{_EL}|del|de\s+la|de\s+los)\s+"
    r"g\s?r\s?u\s?p\s?o[s]?\s+"
    # El nombre termina en coma, punto, "cuya", "presenta" o "que" como palabra
    # suelta ("...PARTIDO POPULAR que plantea..."). Sin un terminador dentro de
    # los 60 caracteres la búsqueda seguiría más adelante y capturaría otro texto.
    r"(?:pol[ií]tico[s]?\s+)?(?:municipal(?:es)?\s+)?(.{3,60}?)(?:\s*,|\.|cuya|presenta|\bque\b|$)",
    re.IGNORECASE,
)

# Proposiciones en euskera: "X udal taldeak aurkezten duen"
_GRUPO_EUSKERA_RE = re.compile(
    r"^(.{3,60}?)\s+udal\s+tald(?:eak|e(?:ak)?)\s+aurkezten",
    re.IGNORECASE,
)

# Variante en euskera: "PROPOSIZIOA, X udal taldearena" / "PROPOSIZIOA X udal
# talde politikoarena" (posesivo: "propuesta DEL grupo X"), en vez de "X udal
# taldeak aurkezten duen" (X presenta). No anclado a ^ porque casi siempre
# viene precedido del número de punto y la palabra PROPOSIZIOA.
_GRUPO_EUSKERA2_RE = re.compile(
    r"proposizioa[,:]?\s+(.{3,60}?)\s+udal\s+tald",
    re.IGNORECASE,
)

# Respaldo: el nombre del partido en cualquier parte del texto, cuando no
# aparece "Grupo Municipal X". Las alternativas más largas van primero para
# evitar capturas parciales.
_PARTIDO_DIRECTO_RE = re.compile(
    r"\b("
    r"EH\s+BILDU|EH-BILDU|EHBILDU|HERRI\s+BATASUNA|EUSKAL\s+HERRIA\s+BILDU"
    r"|ELKARREKIN\s+BILBAO|ELKARREKIN"
    r"|GOAZEN\s+BILBAO|GOAZEN"
    r"|EZKER\s+BATUA[- ]IU|EZKER\s+BATUA|IZQUIERDA\s+UNIDA"
    r"|PSE[- ]EE|PSE\s*EE|PARTIDO\s+SOCIALISTA|SOZIALISTA\s+ABERTZALEAK|GRUPO\s+SOCIALISTA"
    r"|EAJ[- ]PNV|EAJ\s*PNV|PARTIDO\s+NACIONALISTA\s+VASCO"
    r"|PARTIDO\s+POPULAR|GRUPO\s+POPULAR|P\.?P\.?"
    r"|UDALBERRI"
    r"|BILBAO\s+EN\s+COM[ÚU]N"
    r"|ARALAR"
    # "Ciudadanos" es también un sustantivo común ("los ciudadanos"): solo se
    # acepta en mayúsculas o con inicial mayúscula.
    r"|(?-i:CIUDADANOS|Ciudadanos)"
    r"|VOX"
    r"|EQUIPO\s+DE\s+GOBIERNO|GOBIERNO\s+MUNICIPAL|GORBERNU\s+TALDEA"
    r"|GRUPO\s+MIXTO"
    r")\b",
    re.IGNORECASE,
)


# Los puntos "Se da cuenta de..." (resoluciones de Alcaldía, acuerdos de la
# Junta de Gobierno, órdenes forales...) los presenta el Gobierno, nunca un
# grupo. Se resuelven aparte, sin mirar el resto del texto, porque en la
# misma página suelen aparecer otros grupos (censos de los Consejos de
# Distrito, votaciones de otros puntos).
_DA_CUENTA_RE = re.compile(r"^\s*-?\s*\d+[.\-]?\s*se\s+da\s+cuenta", re.IGNORECASE)
# Sobre el texto sin espacios, para tolerar cortes de OCR ("Al caldía")
_DA_CUENTA_EJECUTIVO_RE = re.compile(
    r"ALCALD|GOBIERN|GORBERNU|DELEGA|ORDENFORAL",
)

# Puntos que nunca presenta un grupo político: proposiciones de particulares
# o asociaciones y trámites del propio Pleno (aprobación del acta anterior,
# tomas de posesión, renuncias, declaración de urgencia...).
_SIN_GRUPO_RE = re.compile(
    r"aprobar.{0,90}actas?\s+de\s+l\s?a\s?s?\s+sesi[oó]n"
    r"|toma\s+de\s+posesi[oó]n"
    r"|toma\s+de\s+conocimiento.{0,60}renuncia"
    r"|se\s+da\s+lectura.{0,60}renuncia"
    r"|(?:declaraci[oó]n|ratificaci[oó]n)\s+de\s+(?:la\s+)?u\s?r\s?g\s?e\s?n\s?c\s?i\s?a"
    r"|proposici[oó]n\s+vecinal"
    r"|proposici[oó]n.{0,80}presentad[ao]\s+(?:por\s+)?(?:don|do[ñn]a)\b"
    r"|proposici[oó]n.{0,80}de\s+la\s+asociaci[oó]n"
    r"|proposici[oó]n.{0,80}presentad[ao].{0,60}asociaci[oó]n"
    # Proposición ciudadana del ROM: siempre empieza por "Proposición de fecha..."
    # y la presenta un particular o una asociación (AMPA, comunidad de
    # propietarios...), nunca un grupo.
    r"|^\s*\d+[.\-]?\s*proposici[oó]n\s+d\s?e\s+fecha"
    r"|resultado\s+de\s+la[s]?\s+.{0,20}elecciones\s+municipales"
    r"|premiazko",  # euskera: "deialdia premiazkoa" = declaración de urgencia
    re.IGNORECASE,
)

_PROPUESTA_EJECUTIVA_RE = re.compile(r"^\s*[.\-]?\s*\d*[.\-]*\s*(?:propuesta|proposamena)\b", re.IGNORECASE)
# Enmienda numerada a un artículo de una ordenanza en tramitación: el texto
# no dice quién la presenta, así que queda como Desconocido en lugar de
# atribuirla al Gobierno.
_PROPUESTA_ENMIENDA_RE = re.compile(
    r"(?:propuesta|proposamena)\s*[,:]?\s+de\s+enmienda\b"
    r"|(?:enmienda|modificaci\s?[oó]n)\s*n\s?[uú]\s?mero",
    re.IGNORECASE,
)

# Otros puntos del Gobierno sin "Se da cuenta de...": cita legal ("El artículo
# 123 de la Ley 7/1985..."), ratificación de un acuerdo de un Pleno anterior
# ("El Excmo. Ayuntamiento Pleno, en sesión celebrada...") o acuerdo de la
# Junta de Gobierno.
_LEGAL_EJECUTIVO_RE = re.compile(
    r"^\s*el\s+art[ií]culo\s+\d"
    r"|^\s*el\s+exc(?:m|elent[ií]sim)o\.?\s+ayuntamiento\s+pleno"
    r"|^\s*la\s+junta\s+de\s+gobierno"
    r"|^\s*\d*[.\-]?\s*la\s+alcald"
    r"|^\s*\d*[.\-]?\s*mediante\s+acuerdo"
    r"|^\s*\d*[.\-]?\s*el\s+[aá]rea\s+de"
    r"|^\s*\d*[.\-]?\s*daci[oó]n\s+de\s+cuenta"
    r"|^\s*\d*[.\-]?\s*el\s+pleno\s+de\s+la\s+corporaci[oó]n",
    re.IGNORECASE,
)


# determina el grupo proponente probando, en orden: patrón estructurado
def extrae_grupo(topic: str, text: str = "") -> str:
    if _SIN_GRUPO_RE.search(topic or ""):
        return "Desconocido"
    if _DA_CUENTA_RE.search(topic or ""):
        candidato = re.sub(r"\s+", "", ((topic or "") + (text or "")[:300]).upper())
        if _DA_CUENTA_EJECUTIVO_RE.search(candidato):
            return "EQUIPO DE GOBIERNO"
        return "Desconocido"
    # Se usa canon_grupo() y no normaliza_grupo(), que devuelve el texto tal cual
    # si no reconoce el grupo: una captura sin sentido ("m unicipal") pararía la
    # búsqueda antes de probar los patrones siguientes.
    for src in (topic or "", (text or "")[:600]):
        m = _GRUPO_RE.search(src)
        if m:
            raw = m.group(1).strip()
            # en las conjuntas ("PSE-EE, EH BILDU y PP") cuenta el primero
            raw = re.split(r"\s*[,y]\s+(?:EH|PP|PSE|EAJ|ELK|GOA|UDA)", raw)[0]
            g = canon_grupo(raw)
            if g != "Desconocido":
                return g
    for src in (topic or "", (text or "")[:600]):
        m = _GRUPO_EUSKERA_RE.search(src)
        if m:
            g = canon_grupo(m.group(1))
            if g != "Desconocido":
                return g
    for src in (topic or "", (text or "")[:600]):
        m = _GRUPO_EUSKERA2_RE.search(src)
        if m:
            g = canon_grupo(m.group(1))
            if g != "Desconocido":
                return g
    for src in (topic or "", (text or "")[:900]):
        m = _PARTIDO_DIRECTO_RE.search(src)
        if m:
            g = canon_grupo(m.group(1))
            if g != "Desconocido":
                return g
    # Último recurso: los puntos "Propuesta..." / "PROPOSAMENA..." sin grupo son
    # acuerdos de la Junta de Gobierno elevados al Pleno (presupuestos, créditos,
    # alegaciones, estatutos...); el acta los agrupa bajo "PROPUESTAS-PROPOSAMENAK",
    # aparte de las "PROPOSICIONES" de los grupos. Las propuestas de enmienda
    # quedan fuera (ver _PROPUESTA_ENMIENDA_RE).
    if _PROPUESTA_EJECUTIVA_RE.search(topic or "") and not _PROPUESTA_ENMIENDA_RE.search(topic or ""):
        return "EQUIPO DE GOBIERNO"
    if _LEGAL_EJECUTIVO_RE.search(topic or ""):
        return "EQUIPO DE GOBIERNO"
    return "Desconocido"


# Fin del nombre del particular o de la asociación: coma, punto, la viñeta que
# deja el OCR ("�") o las palabras que suelen seguirle ("mediante la cual",
# "para pedir", "relativa a", "en representación de"...).
_TERM_PARTICULAR = (
    r"(?:\s*,|\.|�|\s+mediante|\s+para\s+(?:pedir|solicitar)"
    r"|\s+en\s+la\s+que|\s+relativa\s+a|\s+denominada"
    r"|\s+en\s+representaci[oó]n|\s+correspondiente|$)"
)
# La primera letra del nombre tiene que ser mayúscula: así no se captura una
# mención genérica ("la Asociación presentó escrito...") cuando el nombre real
# no lleva la palabra clave ("Etxerat Elkartea").
_PARTICULAR_ASOCIACION_RE = re.compile(
    rf"((?:asociaci[oó]n|ampa)\s+(?-i:[A-ZÁÉÍÓÚÑ0-9].{{1,68}}?)"
    rf"|comunidad\s+de\s+propietarios\s+(?-i:(?:de\s+)?[A-ZÁÉÍÓÚÑ0-9].{{1,68}}?)){_TERM_PARTICULAR}",
    re.IGNORECASE,
)
_PARTICULAR_PERSONA_RE = re.compile(
    rf"(?:don|do[ñn]a)\s+((?-i:[A-ZÁÉÍÓÚÑ][\wÁÉÍÓÚÑáéíóúñ.'\-]+"
    rf"(?:\s+[A-ZÁÉÍÓÚÑ][\wÁÉÍÓÚÑáéíóúñ.'\-]+){{0,4}})){_TERM_PARTICULAR}"
)


# Quién presenta una proposición sin grupo político (proposición ciudadana del
# ROM): un particular ("don/doña X") o una asociación, AMPA o comunidad de
# propietarios. Devuelve (nombre, tipo) o None. No devuelve nada si el texto
# no nombra a nadie o si el nombre está anonimizado en la fuente ("#...#").
def extrae_particular(topic: str):
    t = topic or ""
    m = _PARTICULAR_ASOCIACION_RE.search(t)
    # "#" marca un dato anonimizado en la fuente. Se comprueba sobre el nombre
    # capturado y no sobre todo el título, porque a menudo el nombre de la
    # asociación es público y solo está anonimizada la persona que firma.
    if m and "#" not in m.group(1):
        return m.group(1).strip(), "organizacion"
    m = _PARTICULAR_PERSONA_RE.search(t)
    if m and "#" not in m.group(1):
        return m.group(1).strip(), "persona"
    return None


# ID estable y determinista de una proposición a partir de (fecha, tema)
def prop_id(p: dict) -> str:
    import hashlib
    return hashlib.md5((p["date"] + "||" + p["topic"]).encode("utf-8")).hexdigest()[:16]


# true si una 'entidad' del LLM es en realidad un grupo político o el Ayuntamiento
def es_grupo_disfrazado(nombre_entidad: str) -> bool:
    nom = (nombre_entidad or "").strip()
    if not nom or len(nom) > 70:
        return False
    if re.search(r"ayuntamiento\s+de\s+bilbao", nom, re.IGNORECASE):
        return True
    for rex in (_GRUPO_RE, _GRUPO_EUSKERA_RE, _PARTIDO_DIRECTO_RE):
        m = rex.search(nom)
        if m and (m.end() - m.start()) / len(nom) > 0.4:
            grupo_texto = m.group(1) if rex is not _PARTIDO_DIRECTO_RE else m.group(0)
            if canon_grupo(grupo_texto) != "Desconocido":
                return True
    return False
