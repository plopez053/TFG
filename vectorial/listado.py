# -*- coding: utf-8 -*-
"""
Listado de proposiciones y resumen de una proposición, en el RAG vectorial.

- listar(): todas las proposiciones de un tema (o de unas palabras), del más
  reciente al más antiguo. Sale de los metadatos del índice vectorial, sin
  LLM: la crónica solo cabe para una muestra de 40 y aquí se piden todas.
- buscar(): la proposición que pide un mensaje como "resumen de la propuesta
  sobre X del 26-01-2023" (por fecha y por las palabras del título).
- resumir(): resumen de una proposición a partir de todo su debate (cifras,
  posturas de cada grupo, enmiendas); el resultado y el enlace al acta salen
  de los metadatos, no del LLM.

El índice (una entrada por proposición) se construye una vez, al arrancar la
interfaz y en segundo plano: leer los metadatos de los 97.000 fragmentos
tarda unos 16 s.
"""
import math
import os
import re
import threading
import urllib.parse
from collections import Counter
from typing import Dict, List, Optional

from comun.intencion import norm, palabras, raiz, sin_muletillas
from comun.proveedores import texto_llm
from vectorial.generacion import _etiqueta_orador, _titulo_bloque, resolve_pdf_path
from vectorial.recuperacion import _load_tema_rollup, _PARTIDOS_PREGUNTA, strip_accents

POR_PAGINA = 25

# puntos del orden del día que no son propuestas: daciones de cuenta,
# preguntas y la aprobación de las actas anteriores
_NO_PROPUESTA_RE = re.compile(
    r"^\W*\d*\W*(se da cuenta|dar cuenta|preguntas? que formula|galdera|aprobar por unanimidad"
    r"|aprobacion de las? actas?|kontu ematen)", re.I)
_EUSKERA_RE = re.compile(r"^\W*\d*\W*(proposizioa|proposamena|mozioa|galdera)\b", re.I)
_RESULTADOS = {"aprobada": "Aprobada", "rechazada": "Rechazada", "decae": "Decae", "retirada": "Retirada",
               "aprobada con enmienda": "Aprobada con enmienda", "sin resultado": "Sin resultado en el acta"}

# palabras de la pregunta que no dicen de qué trata el listado
_VACIAS_LISTADO = set("""habido hecho hechas han hayan presentado presentados presentadas presentaron
planteado planteadas debatido sido existen existe cuales lista listame listar listado enumera enumerame
muestrame ensename todas todos relacion materia ciudad villa partido popular socialista socialistas
vascos bildu elkarrekin podemos goazen udalberri ciudadanos equipo gobierno pnv eaj jeltzale""".split())


class _Indice:
    def __init__(self):
        self.listo = threading.Event()
        self.props: Dict[str, dict] = {}
        self.error: Optional[str] = None

    def cargar(self, rag):
        try:
            self._cargar(rag)
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            print(f"[!] Índice de proposiciones (vectorial) no disponible: {self.error}", flush=True)
        finally:
            self.listo.set()

    def _cargar(self, rag):
        col = rag.vector_store._collection
        agg: Dict[str, dict] = {}
        off = 0
        while True:
            r = col.get(include=["metadatas"], limit=20000, offset=off)
            if not r["ids"]:
                break
            off += len(r["ids"])
            for cid, m in zip(r["ids"], r["metadatas"]):
                pid = m.get("prop_id")
                if not pid:
                    continue
                a = agg.setdefault(pid, {"pid": pid, "date": m.get("date", ""), "topic": m.get("topic", ""),
                                         "grupo": m.get("grupo_proponente") or "", "resultado": m.get("resultado") or "",
                                         "source": m.get("source", ""), "paginas": [], "votos": Counter(),
                                         "temas": set(), "primero": (10 ** 9, None)})
                if m.get("page") is not None:
                    a["paginas"].append(int(m["page"]))
                if m.get("vote_result"):
                    a["votos"][m["vote_result"]] += 1
                if m.get("tema_principal"):
                    a["temas"].add(m["tema_principal"])
                a["temas"].update(k for k, v in m.items() if k.startswith("tf_") and v)
                ci = int(m.get("chunk_index", 0) or 0)
                if ci < a["primero"][0]:
                    a["primero"] = (ci, cid)

        # título legible: el resumen del índice de proposiciones; si no hay, la
        # parte dispositiva del primer fragmento
        resumenes = {}
        store = rag._indice_proposiciones()
        if store is not None:
            rp = store._collection.get(include=["metadatas", "documents"])
            for m, d in zip(rp["metadatas"], rp["documents"]):
                resumenes[m.get("prop_id")] = (m.get("topic", ""), d)
        sin_resumen = [a["primero"][1] for p, a in agg.items() if p not in resumenes and a["primero"][1]]
        primeros = {}
        for i in range(0, len(sin_resumen), 500):
            r = col.get(ids=sin_resumen[i:i + 500], include=["documents", "metadatas"])
            for m, d in zip(r["metadatas"], r["documents"]):
                primeros[m.get("prop_id")] = d

        for pid, a in agg.items():
            if pid in resumenes:
                topic, doc = resumenes[pid]
                texto = _quita_prefijo(doc, topic)
            else:
                texto = primeros.get(pid, "")
                m = re.search(r"tenor literal siguiente\s*:?(.*)", texto, re.I | re.S)
                texto = m.group(1) if m else ""
            texto = re.split(r"\s(?:Temas|Resultado)\s*:", texto)[0]
            texto = _CABECERA_RE.sub(" ", re.sub(r"\s+", " ", texto)).strip(" .:-")
            primera = re.split(r"(?<=[a-záéíóúñ)])\.\s", texto)[0]
            a["resumen"] = texto
            a["titulo"] = _titulo_oficial(a["topic"]) or _corta(primera, 170) or _titulo_bloque(a["topic"])
            a["buscable"] = norm(a["titulo"] + " " + a["resumen"] + " " + a["topic"])
            a["voto"] = a["votos"].most_common(1)[0][0] if a["votos"] else ""
            a["pagina"] = min(a["paginas"]) if a["paginas"] else None
            a["pagina_fin"] = max(a["paginas"]) if a["paginas"] else None
            a["num"] = _numero_punto(a["topic"])
            a["propuesta"] = not _NO_PROPUESTA_RE.search(strip_accents(a["topic"].lower()))
            del a["votos"], a["paginas"], a["primero"], a["resumen"]

        # actas bilingües: el mismo punto, en castellano y en euskera; se queda el castellano
        vistos = {}
        for pid, a in agg.items():
            if a["num"] is None:
                continue
            clave = (a["date"], a["num"])
            otro = vistos.get(clave)
            if otro is None:
                vistos[clave] = pid
            elif _EUSKERA_RE.search(strip_accents(agg[otro]["topic"].lower())):
                agg[otro]["duplicado"] = True
                vistos[clave] = pid
            else:
                a["duplicado"] = True
        # puntos que se tragaron el resto de la sesión (más de 15 páginas): el
        # resultado y las páginas se recalculan con su texto propio (ver
        # _texto_propio), porque el último resultado del bloque puede ser de otro punto
        from vectorial.indexado import _extraer_resultado
        for a in agg.values():
            if a.get("duplicado") or a["pagina"] is None or a["pagina_fin"] - a["pagina"] <= 15:
                continue
            r = col.get(where={"prop_id": a["pid"]}, include=["documents", "metadatas"])
            partes = sorted(zip(r["metadatas"], r["documents"]), key=lambda x: int(x[0].get("chunk_index", 0) or 0))
            trozos, paginas = _texto_propio(partes, a["num"])
            voto = _extraer_resultado("\n".join(d for _, d in trozos))
            if voto:
                a["voto"] = voto
                a["resultado_texto"] = _resultado_de(voto, resultado_legible(a))
            if paginas:
                a["pagina"], a["pagina_fin"] = min(paginas), max(paginas)
        self.props = {p: a for p, a in agg.items() if not a.get("duplicado")}
        print(f"[+] Índice de proposiciones (vectorial): {len(self.props)} puntos", flush=True)


INDICE = _Indice()


def precargar(rag):
    threading.Thread(target=INDICE.cargar, args=(rag,), daemon=True).start()


def _indice(rag) -> Dict[str, dict]:
    if not INDICE.listo.is_set() and not INDICE.props and INDICE.error is None:
        if not getattr(INDICE, "_lanzado", False):
            INDICE._lanzado = True
            precargar(rag)
    INDICE.listo.wait(timeout=120)
    return INDICE.props


# el resumen del índice de proposiciones empieza por el título del punto (con
# los espacios normalizados y cortado): se quita hasta donde deja de coincidir
def _quita_prefijo(doc: str, topic: str) -> str:
    d, t = re.sub(r"\s+", " ", doc).strip(), re.sub(r"\s+", " ", topic).strip()
    k = 0
    while k < min(len(d), len(t)) and d[k] == t[k]:
        k += 1
    return d[k:] if k > 20 else d


# título oficial de las actas recientes: "...acuerdo plenario relativo a X."
_TITULO_OFICIAL_RE = re.compile(
    r"acuerdo\s+plenario\s+(?:relativo\s+a\s+|relativa\s+a\s+|para\s+|sobre\s+|en\s+relaci[oó]n\s+(?:con|a)\s+"
    r"|referente\s+a\s+|en\s+materia\s+de\s+|mediante\s+el\s+cual\s+)(.{15,300}?)(?:\.\s|\s+(?-i:[A-ZÁÉÍÓÚÑ][A-ZÁÉÍÓÚÑ .()-]+)\s+udal\s+talde|$)",
    re.I)


# cabecera de cada página del acta, que se cuela en el texto
_CABECERA_RE = re.compile(r"\s*(Udalbatza\w*\s+Idazkaritza\s+Nagusia|Secretar[ií]a\s+General\s+del\s+Pleno"
                          r"|P\s*[áa]\s*g\s*i\s*n\s*a\s*\d+\s*\|\s*\d+)\s*", re.I)


def _titulo_oficial(topic: str) -> str:
    m = _TITULO_OFICIAL_RE.search(_CABECERA_RE.sub(" ", re.sub(r"\s+", " ", topic or "")))
    if not m:
        return ""
    t = re.sub(r"\s+", " ", m.group(1)).strip(" .,:")
    return _corta(t[0].upper() + t[1:], 170)


def _corta(t: str, n: int) -> str:
    return t if len(t) <= n else t[:n].rsplit(" ", 1)[0] + "…"


def _numero_punto(topic: str) -> Optional[int]:
    m = re.match(r"^\W*(\d{1,3})\b", topic or "")
    return int(m.group(1)) if m else None


def _clave_fecha(d: str):
    try:
        dd, mm, aa = d.split("-")
        return (int(aa), int(mm), int(dd))
    except ValueError:
        return (0, 0, 0)


def url_acta(a: dict, pagina: Optional[int] = None) -> Optional[str]:
    ruta = resolve_pdf_path(a.get("source", ""))
    if not ruta or not os.path.exists(ruta):
        return None
    anio = os.path.basename(os.path.dirname(ruta))
    p = pagina or a.get("pagina")
    return f"/acta/{anio}/{urllib.parse.quote(os.path.basename(ruta))}" + (f"#page={p}" if p else "")


def resultado_legible(a: dict) -> str:
    if a.get("resultado_texto"):
        return a["resultado_texto"]
    return _RESULTADOS.get((a.get("resultado") or "").lower(), (a.get("resultado") or "").capitalize() or "—")


# ---------------------------------------------------------------------------
# Listado
# ---------------------------------------------------------------------------

def _tema(q_norm: str):
    rollup = _load_tema_rollup()
    for label_norm, label_display in rollup.get("detect", []):
        if re.search(rf"\b{re.escape(label_norm)}\b", q_norm):
            slug = rollup.get("parent_slug", {}).get(label_display)
            return label_display, label_norm, set(rollup["filter_values"].get(label_display, [label_display])), slug
    return None


def _de_tema(a: dict, valores: set, slug: Optional[str]) -> bool:
    return bool(a["temas"] & valores) or (slug is not None and f"tf_{slug}" in a["temas"])


# palabras del asunto: la más rara entre las proposiciones (y cualquier otra
# casi igual de rara, < 1 %). No se exigen todas porque muchas son genéricas
# ("situación" en "la situación de las personas sin hogar")
def _por_palabras(props: List[dict], ws: List[str]) -> List[dict]:
    regex = {w: re.compile(r"\b" + re.escape(raiz(w))) for w in ws}
    df = {w: sum(1 for a in props if regex[w].search(a["buscable"])) for w in ws}
    ws = [w for w in ws if df[w] > 0]
    if not ws:
        return []
    rara = min(ws, key=lambda w: df[w])
    exigidas = {rara} | {w for w in ws if df[w] <= 0.01 * len(props)}
    return [a for a in props if all(regex[w].search(a["buscable"]) for w in exigidas)]


def listar(rag, pregunta: str) -> Optional[dict]:
    props = [a for a in _indice(rag).values() if a["propuesta"]]
    if not props:
        return None
    pregunta = sin_muletillas(pregunta)
    q = norm(pregunta)
    criterio = []

    grupo = None
    q_sin_grupo = q
    for patron, g in _PARTIDOS_PREGUNTA:
        if re.search(patron, pregunta, re.I):
            grupo = grupo or g
            q_sin_grupo = re.sub(patron, " ", q_sin_grupo, flags=re.I)

    tema = _tema(q_sin_grupo)
    ws = [w for w in palabras(q_sin_grupo) if w not in _VACIAS_LISTADO]
    if tema:
        ws = [w for w in ws if w not in tema[1].split()]

    elegidas = None
    if tema:
        display, etiqueta, valores, slug = tema
        base = [a for a in props if _de_tema(a, valores, slug)]
        nombre = display
        # "desahucios", "tranvía": un subtema o sinónimo que la taxonomía lleva
        # a su tema padre. Se filtra dentro del tema por el subtema (en los
        # metadatos) o por esas palabras, para no listar el tema entero
        if raiz(etiqueta.split()[0]) != raiz(norm(display).split()[0]) or len(etiqueta.split()) > 1:
            subs = {v for v in valores if raiz(norm(v)) == raiz(etiqueta)}
            lw = [w for w in etiqueta.split() if len(w) >= 3]
            sub = [a for a in base if (a["temas"] & subs)
                   or all(re.search(r"\b" + re.escape(raiz(w)), a["buscable"]) for w in lw)]
            if sub:
                # con su tilde, si es un subtema de la taxonomía ("tranvía")
                base, nombre = sub, (sorted(subs)[0] if subs else etiqueta)
        if ws:
            dentro = _por_palabras(base, ws)
            if dentro:
                elegidas = dentro
                criterio.append(f"{nombre} (tema «{display}») y que mencionan {', '.join(ws)}")
        if elegidas is None:
            elegidas = base
            criterio.append(f"tema «{display}», incluidos sus subtemas" if nombre == display
                            else f"{nombre} (dentro del tema «{display}»)")
        tema = (nombre,) + tema[1:]
    elif ws:
        elegidas = _por_palabras(props, ws)
        criterio.append(f"título o resumen con «{' '.join(ws)}»")
    elif grupo:
        elegidas = props
    else:
        # ni tema, ni asunto, ni grupo: no hay nada que listar; sigue la crónica
        return None

    if grupo:
        elegidas = [a for a in elegidas if (a["grupo"] or "").upper() == grupo.upper()]
        criterio.append(f"presentadas por {grupo}")
    anios = [int(x) for x in re.findall(r"\b(20\d{2})\b", q)]
    if anios:
        ini, fin = min(anios), max(anios)
        elegidas = [a for a in elegidas if ini <= _clave_fecha(a["date"])[0] <= fin]
        criterio.append(f"años {ini}-{fin}" if ini != fin else f"año {ini}")

    elegidas.sort(key=lambda a: (_clave_fecha(a["date"]), a["num"] or 0), reverse=True)
    return {"titulo": _titulo_listado(pregunta, tema, ws, grupo), "criterio": "; ".join(criterio),
            "items": [_item(a) for a in elegidas]}


def _titulo_listado(pregunta, tema, ws, grupo) -> str:
    asunto = tema[0] if tema and not ws else " ".join(ws) if ws else (tema[0] if tema else "")
    t = f"Proposiciones sobre {asunto}" if asunto else "Proposiciones"
    return t + (f" de {grupo}" if grupo else "")


def _item(a: dict) -> dict:
    grupo = a["grupo"] if a["grupo"] and a["grupo"] != "Desconocido" else "—"
    return {"id": a["pid"], "fecha": a["date"], "grupo": grupo, "titulo": a["titulo"],
            "resultado": resultado_legible(a), "url": url_acta(a)}


# ---------------------------------------------------------------------------
# Búsqueda de una proposición concreta ("resumen de la propuesta X del <fecha>")
# ---------------------------------------------------------------------------

def buscar(rag, mensaje: str, fecha: Optional[str]) -> Optional[dict]:
    props = list(_indice(rag).values())
    ws = [w for w in palabras(mensaje) if w not in _VACIAS_LISTADO]
    if fecha:
        props = [a for a in props if a["date"] == fecha]
        if not props:
            return {"tipo": "nada", "motivo": f"No hay ningún punto del Pleno con fecha {fecha} en las actas."}
    if not ws:
        if fecha and len(props) == 1:
            return {"tipo": "uno", "id": props[0]["pid"]}
        if fecha:
            props.sort(key=lambda a: a["num"] or 0)
            return {"tipo": "varios", "titulo": f"Puntos del Pleno del {fecha}", "items": [_item(a) for a in props]}
        return None
    # cada palabra pesa según lo rara que es entre todas las proposiciones:
    # en "el aparcamiento de Miribilla" decide Miribilla, no aparcamiento
    todas = list(_indice(rag).values())
    peso = {}
    for w in set(ws):
        rx = re.compile(r"\b" + re.escape(raiz(w)))
        df = sum(1 for a in todas if rx.search(a["buscable"]))
        peso[w] = (rx, math.log((len(todas) + 1) / (df + 1)) if df else 0.0)
    puntos = sorted(((sum(p for rx, p in peso.values() if rx.search(a["buscable"])), a) for a in props),
                    key=lambda x: -x[0])
    puntos = [(s, a) for s, a in puntos if s > 0]
    if not puntos:
        if fecha:
            props.sort(key=lambda a: a["num"] or 0)
            return {"tipo": "varios", "titulo": f"Puntos del Pleno del {fecha}",
                    "nota": f"Ningún punto de ese pleno menciona «{' '.join(ws)}». Estos son todos los del día.",
                    "items": [_item(a) for a in props]}
        return {"tipo": "nada", "motivo": "No he encontrado ninguna proposición con esas palabras en el título."}
    mejor = puntos[0][0]
    empatadas = [a for s, a in puntos if s >= mejor - 1e-9]
    if len(empatadas) == 1:
        return {"tipo": "uno", "id": empatadas[0]["pid"]}
    empatadas.sort(key=lambda a: _clave_fecha(a["date"]), reverse=True)
    return {"tipo": "varios", "titulo": "Proposiciones que encajan con la petición",
            "items": [_item(a) for a in empatadas]}


# ---------------------------------------------------------------------------
# Resumen de una proposición
# ---------------------------------------------------------------------------

PROMPT_RESUMEN = """Eres un analista del Pleno del Ayuntamiento de Bilbao. Abajo tienes el texto
completo del acta para UN punto del orden del día: la propuesta y su debate. Los fragmentos llevan
delante [Habla: ORADOR (grupo)] cuando se sabe quién habla. Las actas son bilingües: ignora el texto
en euskera, que es la traducción del castellano.

Escribe en español un resumen con estas secciones, en este orden y con estos títulos en negrita:

**Qué se propone**: la propuesta en 2-4 frases (la parte dispositiva, lo que se pide votar).

**Datos y cifras**: lista con los datos concretos que aparezcan en el texto: importes en euros,
presupuestos, número de viviendas, plazas, personas afectadas, plazos, fechas, porcentajes, calles o
barrios. Cada dato con su contexto en pocas palabras. Copia las cifras tal y como vienen. No cuentes
como dato el número del punto, la fecha del pleno ni los recuentos de la votación. Si no hay ninguna
cifra en el texto, escribe "El acta no recoge cifras concretas en este punto."

**El debate**: una viñeta por grupo u orador que interviene, con su postura (a favor, en contra,
abstención, propone enmienda) y su argumento principal. No atribuyas a un grupo lo que dice otro:
guíate por [Habla: ...]. No copies la etiqueta [Habla: ...].

**Enmiendas**: quién las presenta y qué cambian. Si no hay, omite esta sección entera.

Reglas: usa SOLO el texto de abajo; no inventes cifras, nombres ni posturas. Escribe todo en
castellano y copia las cifras de la parte en castellano del acta (no "14 € orduko" ni "%50"). No escribas el resultado
de la votación (se añade aparte). No escribas introducciones ni conclusiones.

TÍTULO DEL PUNTO: {titulo}
FECHA: {fecha}
TEXTO DEL ACTA:
{texto}
"""

MAX_TEXTO = 24000


# comienzo de otro punto del orden del día ("33. PREGUNTAS...", "34. INICIATIVA
# VECINAL...") o cierre de la sesión
_PUNTO_RE = re.compile(r"\n\s*(?:-\s*)?(\d{1,3})\s*[.-]\s*-?\s*(?:PROPOSICI|PROPUESTA|INICIATIVA|MOCI|PROPOSAMENA|"
                       r"PROPOSIZIOA|EKIMENA|Se da cuenta|RUEGOS|PREGUNTAS|DECLARACI)", re.I)
_CIERRE_RE = re.compile(r"levanta\s+la\s+sesi[oó]n", re.I)
_CABECERA_FRAG_RE = re.compile(r"^ASUNTO:[^\n]*\n(?:ORADOR:[^\n]*\n)?\s*")


def _resultado_de(voto: str, por_defecto: str) -> str:
    v = strip_accents((voto or "").lower())
    if re.search(r"\bdecaen?\b", v):
        return "Decae"
    if re.search(r"(rechaza|desestima)\w*\s+(?:la\s+)?(?:proposici|propuesta|moci|iniciativa)", v):
        return "Rechazada"
    if re.search(r"(aprueba|acepta)\w*\s+(?:la\s+)?(?:proposici|propuesta|moci|iniciativa)", v):
        return "Aprobada"
    if re.search(r"retirad|se retira", v):
        return "Retirada"
    return por_defecto


# Fragmentos de la proposición, en orden, hasta donde empieza el punto siguiente.
# En algunos plenos el índice deja el resto de la sesión dentro de la última
# proposición; sin cortar, los votos y las cifras serían de otros puntos.
def _texto_propio(partes, num: Optional[int]):
    trozos, paginas = [], []
    for i, (m, d) in enumerate(partes):
        d = _CABECERA_FRAG_RE.sub("", d).strip()
        corte = None
        for mm in _PUNTO_RE.finditer("\n" + d):
            if num is not None and int(mm.group(1)) != num and (i > 0 or mm.start() > 0):
                corte = max(0, mm.start() - 1)
                break
        c = _CIERRE_RE.search(d)
        if c and (corte is None or c.start() < corte):
            corte = c.start()
        if corte is not None:
            d = d[:corte]
        if d.strip():
            trozos.append((m, d))
            if m.get("page") is not None:
                paginas.append(int(m["page"]))
        if corte is not None:
            break
    return trozos, paginas


def resumir(rag, pid: str) -> str:
    from vectorial.indexado import _extraer_resultado
    a = _indice(rag).get(pid)
    r = rag.vector_store.get(where={"prop_id": pid}, include=["documents", "metadatas"])
    if not r["ids"]:
        return "No he encontrado el texto de esa proposición en el índice."
    if a is None:  # una copia en euskera descartada del listado
        m0 = r["metadatas"][0]
        a = {"pid": pid, "date": m0.get("date", ""), "grupo": m0.get("grupo_proponente", ""),
             "resultado": m0.get("resultado", ""), "source": m0.get("source", ""),
             "titulo": _titulo_bloque(m0.get("topic", "")), "voto": m0.get("vote_result", ""),
             "num": _numero_punto(m0.get("topic", ""))}
    partes = sorted(zip(r["metadatas"], r["documents"]), key=lambda x: int(x[0].get("chunk_index", 0) or 0))
    trozos, paginas = _texto_propio(partes, a.get("num"))
    bruto = "\n".join(d for _, d in trozos)
    voto = _extraer_resultado(bruto) or a.get("voto") or ""
    resultado = _resultado_de(voto, resultado_legible(a))

    texto = "\n\n".join(_etiqueta_orador(m) + d for m, d in trozos)
    if len(texto) > MAX_TEXTO:
        # el principio (propuesta y primeras intervenciones) y el final (enmiendas y votación)
        texto = texto[:MAX_TEXTO * 2 // 3] + "\n\n[...]\n\n" + texto[-MAX_TEXTO // 3:]
    cuerpo = texto_llm(rag.invoke_llm(PROMPT_RESUMEN.format(titulo=a["titulo"], fecha=a["date"], texto=texto)))
    cuerpo = re.sub(r"\[Habla:[^\]]*\]\s*", "", cuerpo).strip()

    cab = f"### {a['titulo']}\n\n**{a['date']}** · Presenta: **{a['grupo'] or '—'}** · Resultado: **{resultado}**\n\n"
    pie = f"\n\n**Resultado y votos (según el acta):** {voto or resultado}"
    p_ini, p_fin = (min(paginas), max(paginas)) if paginas else (None, None)
    url = url_acta(a, p_ini)
    if url:
        rango = "" if not p_ini else (f" (Pág. {p_ini})" if p_ini == p_fin else f" (Págs. {p_ini}-{p_fin})")
        pie += f"\n\n📄 *Fuente:* [Ver PDF - Acta {a['date']}{rango}]({url})"
    return cab + cuerpo + pie
