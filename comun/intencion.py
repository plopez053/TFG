# -*- coding: utf-8 -*-
"""
Qué pide el mensaje en la interfaz, antes de pasarlo a un sistema: un listado
de proposiciones, elegir una de la lista por su número o el resumen (ficha en
el GraphRAG) de una propuesta concreta. Cualquier otro mensaje lo responde el
sistema del perfil. Lo usan los dos perfiles para que se comporten igual.
"""
import re
import unicodedata
from typing import List, Optional

MESES = {"enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6, "julio": 7,
         "agosto": 8, "septiembre": 9, "setiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12}


def norm(texto: str) -> str:
    t = unicodedata.normalize("NFD", (texto or "").lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", t).strip()


_SUJETO = r"(propuestas?|proposicion(?:es)?|mocion(?:es)?|iniciativas?)"

# "¿Qué propuestas sobre vivienda ha habido?", "lista las proposiciones sobre
# desahucios", "proposiciones del PP sobre aparcamientos"
_LISTADO_RE = [
    re.compile(rf"^\W*(que|cuales)\s+(son\s+)?(las\s+|han\s+sido\s+las\s+)?{_SUJETO}\b"),
    re.compile(rf"\b(lista|listame|listar|listado|enumera|enumerame|muestrame|ensename|dame)\b.*\b{_SUJETO}\b"),
    re.compile(rf"^\W*(todas\s+las\s+)?{_SUJETO}\s+(sobre|de|del|acerca|relacionad|presentad|que)\b"),
]
# pide lo que se dijo o se argumentó: eso es la crónica, no un listado
_NO_LISTADO_RE = re.compile(r"\b(argument|opin|dijo|dijeron|dicho|postura|debati|por que|razon|motiv|cuant)")


def es_listado(pregunta: str) -> bool:
    q = norm(pregunta)
    return any(r.search(q) for r in _LISTADO_RE) and not _NO_LISTADO_RE.search(q)


# "7", "la 7", "resume la 7", "hazme un resumen de la número 12", "ficha de la 3"
_RELLENO = (r"resumen|resume|resumeme|resumir|hazme|haz|dame|quiero|ver|veamos|muestrame|ensename|ficha|"
            r"detalle|detalles|abre|abreme|de|del|la|el|lo|un|una|numero|num|n|no|propuesta|proposicion|"
            r"punto|opcion|elijo|escojo|me|interesa|y|por|favor|sobre")
_NUMERO_RE = re.compile(rf"^(?:(?:{_RELLENO})\s+)*#?(\d{{1,3}})(?:\s+(?:{_RELLENO}))*$")


def numero_elegido(mensaje: str) -> Optional[int]:
    q = re.sub(r"[¿?¡!.,:;º°ª]", " ", norm(mensaje))
    q = re.sub(r"\s+", " ", q).strip()
    m = _NUMERO_RE.match(q)
    return int(m.group(1)) if m else None


# "hazme un resumen de la propuesta sobre el tranvía del 26-01-2023"
_RESUMEN_RE = re.compile(r"\b(resum\w*|detalle\w*|detalla\w*|ficha|explica\w*|cuentame|amplia\w*|profundiza\w*)\b")
_OBJETO_RE = re.compile(rf"\b({_SUJETO}|punto|acuerdo)\b")


def pide_resumen(mensaje: str) -> bool:
    q = norm(mensaje)
    return bool(_RESUMEN_RE.search(q) and _OBJETO_RE.search(q)) and not es_listado(mensaje)


# fecha DD-MM-YYYY (o con / o .) o "26 de enero de 2023"
def fecha_en(mensaje: str) -> Optional[str]:
    q = norm(mensaje)
    m = re.search(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](20\d{2})\b", q)
    if m:
        return f"{int(m.group(1)):02d}-{int(m.group(2)):02d}-{m.group(3)}"
    m = re.search(r"\b(\d{1,2})\s+de\s+(" + "|".join(MESES) + r")\s+(?:de\s+|del\s+)?(20\d{2})\b", q)
    if m:
        return f"{int(m.group(1)):02d}-{MESES[m.group(2)]:02d}-{m.group(3)}"
    return None


# muletillas que no dicen de qué trata la pregunta ("la situación de", "el tema
# de", "en Bilbao"...): no se buscan en los títulos
_MULETILLAS_RE = re.compile(r"\b(la situaci[oó]n de|el tema de|el asunto de|la cuesti[oó]n de|el problema de"
                            r"|los problemas de|en (la ciudad de )?bilbao|de bilbao)\b", re.I)


def sin_muletillas(texto: str) -> str:
    return re.sub(r"\s+", " ", _MULETILLAS_RE.sub(" ", texto or "")).strip()


# palabras con contenido de la petición, para buscar la propuesta por su título
_VACIAS = set("""
a al algo alguna alguno ante con contra de del desde donde el ella en entre era es esa ese eso esta este
esto ha hace hazme haz la las le les lo los mas me mi muy no nos o para pero por que quien se sea sin
sobre su sus te tu un una uno unos unas y ya dame quiero ver resumen resume resumir ficha detalle
detalles explica explicame cuentame propuesta propuestas proposicion proposiciones mocion mociones
iniciativa iniciativas punto pleno bilbao ayuntamiento municipal grupo presentada presento presentado
fecha dia acta sesion favor hubo hay sobre acerca relacionada relacionadas tema temas son fue fueron
sido estan han situacion asunto asuntos cuestion cuestiones relativa relativas relativo referente ambito
enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre
""".split())


def palabras(texto: str) -> List[str]:
    q = re.sub(r"\b\d{1,2}[-/.]\d{1,2}[-/.]\d{4}\b|\b20\d{2}\b", " ", norm(texto))
    return [w for w in re.findall(r"[a-zñ]{3,}", q) if w not in _VACIAS]


# raíz corta para comparar sin plurales ni género ("aparcamientos" ~ "aparcamiento")
def raiz(w: str) -> str:
    return w[:max(4, len(w) - 2)] if len(w) > 5 else w


# coincidencias de las palabras de la petición con un título (por raíz)
def puntuacion(peticion: List[str], titulo: str) -> int:
    t = norm(titulo)
    return sum(1 for w in set(peticion) if re.search(r"\b" + re.escape(raiz(w)), t))
