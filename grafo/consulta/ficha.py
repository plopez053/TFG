# -*- coding: utf-8 -*-
"""
Listado de proposiciones y ficha de una proposición, en el GraphRAG.

- listar(): todas las proposiciones que pide la pregunta, con la consulta
  determinista de consulta_directa (forma "lista") sin límite; la interfaz
  las pagina. No pasa por el LLM.
- buscar(): la proposición que pide un mensaje como "ficha de la propuesta
  sobre X del 26-01-2023" (por fecha y palabras del título).
- ficha(): todo lo que el grafo sabe de una proposición (temas y su jerarquía,
  lugares, entidades, enmiendas, quién intervino y con qué postura, voto de
  cada grupo y de cada concejal) y sus conexiones: otras proposiciones que
  comparten barrio o entidad, a lo largo de los años. Las conexiones son lo
  que el RAG vectorial no puede dar: salen de recorrer el grafo.

Todo son consultas SPARQL acotadas a la proposición (VALUES), que se
muestran en el panel lateral.
"""
import math
import os
import re
import urllib.parse
from collections import Counter, defaultdict
from typing import Dict, List, Optional

from rdflib import URIRef

from comun.intencion import norm, palabras, raiz, sin_muletillas
from grafo.consulta.consulta_directa import forma
from grafo.consulta.pregunta import analizar
from grafo.consulta.recursos import _ejecutar, _load_graph, _PREFIXES

BO = "http://bilbao.tfg/ontology#"
BR = "http://bilbao.tfg/resource/"

_RESULTADOS = {"Aprobada": "Aprobada", "AprobadaConEnmienda": "Aprobada con enmienda", "Rechazada": "Rechazada",
               "Decae": "Decae", "Retirada": "Retirada", "SinResultado": "Sin resultado en el acta"}
_POSTURAS = {"a_favor": "a favor", "en_contra": "en contra", "abstencion": "abstención", "neutral": "sin postura clara",
             "enmienda": "propone enmienda"}
_TIPOS = {"proposicion_grupo": "Proposición de grupo", "propuesta_gobierno": "Propuesta del gobierno municipal",
          "proposicion_ciudadana": "Iniciativa vecinal", "enmienda_articulado": "Enmienda al articulado"}

# una entidad que sale en más proposiciones que esto (Gobierno Vasco: 814) no
# conecta nada en particular
MAX_PROPS_ENTIDAD = 40


def _sel(sparql: str) -> list:
    return _ejecutar(_load_graph(), _PREFIXES + "\n" + sparql)


# SPARQL devuelve "None" en las variables OPTIONAL sin valor
def _v(x) -> str:
    return "" if x in (None, "None") else str(x)


def _grupo(x) -> str:
    x = _v(x)
    return "—" if not x or x == "Desconocido" else x


def _local(uri: str) -> str:
    return str(uri).rsplit("#", 1)[-1].rsplit("/", 1)[-1]


def _resultado(uri: Optional[str]) -> str:
    return _RESULTADOS.get(_local(uri), _local(uri)) if uri and uri != "None" else "—"


# resúmenes de la ficha: enteros, solo sin saltos ni espacios repetidos
def _completo(t: str) -> str:
    return re.sub(r"\s+", " ", t or "").strip()


def _corta(t: str, n: int = 170) -> str:
    t = re.sub(r"\s+", " ", t or "").strip()
    return t if len(t) <= n else t[:n].rsplit(" ", 1)[0] + "…"


def url_acta(fuente: str, pagina) -> Optional[str]:
    partes = re.split(r"[\\/]", fuente or "")
    if len(partes) < 2:
        return None
    anio, fichero = partes[-2], partes[-1]
    if not re.fullmatch(r"\d{4}", anio):
        return None
    return f"/acta/{anio}/{urllib.parse.quote(fichero)}" + (f"#page={pagina}" if pagina not in (None, "", "None") else "")


def _cita(uri: str) -> dict:
    g = _load_graph()
    u = URIRef(uri)
    fuente = g.value(u, URIRef(BO + "fuentePdf"))
    pagina = g.value(u, URIRef(BO + "pagina"))
    return {"url": url_acta(str(fuente or ""), pagina), "pagina": str(pagina) if pagina else None}


# ---------------------------------------------------------------------------
# Listado
# ---------------------------------------------------------------------------

def listar(pregunta: str) -> Optional[dict]:
    from grafo.consulta.respuesta import _consulta_directa_ejecutada, _norm_q, _preparar_asunto
    pregunta = sin_muletillas(pregunta)
    g = _load_graph()
    a = analizar(pregunta)
    if a.fuera_de_alcance or forma(_norm_q(pregunta)) != "lista":
        return None
    _preparar_asunto(g, a, pregunta)
    if not (a.temas or a.asunto_raices or a.asunto_temas or a.grupos or a.anios or a.fecha or a.resultado
            or a.ciudadana):
        return None
    r = _consulta_directa_ejecutada(g, pregunta, a, False, listado=True)
    if not r:
        return None
    sparql, rows = r

    # una fila por proposición; si alguna "trata" del asunto, fuera las que solo lo mencionan
    por_p: Dict[str, dict] = {}
    for row in rows:
        p = row.get("p")
        if p and p not in por_p:
            por_p[p] = row
    solo_menciones = False
    if any(r.get("relacion") == "trata" for r in por_p.values()):
        por_p = {p: r for p, r in por_p.items() if r.get("relacion") != "menciona"}
    elif any(r.get("relacion") == "menciona" for r in por_p.values()):
        solo_menciones = True

    items = []
    for p, row in por_p.items():
        cita = _cita(p)
        items.append({"id": p, "fecha": row.get("fecha", ""), "grupo": _grupo(row.get("grupo")),
                      "titulo": _titulo(_v(row.get("titulo"))), "resultado": _resultado(_v(row.get("resultado"))),
                      "url": cita["url"]})

    partes = []
    if a.temas:
        partes.append("sobre " + ", ".join(e for _, e in a.temas))
    if a.asunto:
        partes.append("sobre " + " ".join(a.asunto))
    if a.grupos:
        partes.append("de " + ", ".join(n for _, n in a.grupos))
    if a.anios:
        partes.append(f"en {a.anios[0]}" if a.anios[0] == a.anios[1] else f"entre {a.anios[0]} y {a.anios[1]}")
    if a.fecha:
        partes.append(f"del pleno del {a.fecha}")
    titulo = "Proposiciones " + " ".join(partes) if partes else "Proposiciones"
    criterio = "consulta SPARQL determinista (sin LLM)"
    if solo_menciones:
        criterio = ("ninguna proposición trata de ello; estas lo mencionan entre sus entidades. "
                    + criterio)
    return {"titulo": titulo, "criterio": criterio, "items": items, "sparql": sparql}


def _titulo(t: Optional[str], n: int = 170) -> str:
    t = re.sub(r"\s+", " ", t or "").strip()
    primera = re.split(r"(?<=[a-záéíóúñ)])\.\s", t)[0]
    return _corta(primera, n)


# ---------------------------------------------------------------------------
# Búsqueda de una proposición concreta
# ---------------------------------------------------------------------------

_INDICE_TITULOS: Optional[List[dict]] = None


def _indice_titulos() -> List[dict]:
    global _INDICE_TITULOS
    if _INDICE_TITULOS is None:
        rows = _sel("""SELECT ?p ?fecha ?num ?grupo ?resultado ?res ?tt WHERE {
  ?p a bo:Proposicion ; bo:fecha ?fecha .
  OPTIONAL { ?p bo:resumen ?res } OPTIONAL { ?p bo:tituloTopic ?tt }
  OPTIONAL { ?p bo:presentadaPor ?g . ?g rdfs:label ?grupo }
  OPTIONAL { ?p bo:tieneResultado ?resultado } }""")
        vistos = {}
        for r in rows:
            p = r["p"]
            if p in vistos:
                continue
            tt = _v(r.get("tt"))
            m = re.match(r"^\W*(\d{1,3})\b", tt)
            vistos[p] = {"id": p, "fecha": r.get("fecha", ""), "grupo": _grupo(r.get("grupo")),
                         "titulo": _titulo(_v(r.get("res")) or tt), "resultado": _resultado(_v(r.get("resultado"))),
                         "num": int(m.group(1)) if m else 0,
                         "buscable": norm(_v(r.get("res")) + " " + tt)}
        _INDICE_TITULOS = list(vistos.values())
    return _INDICE_TITULOS


def _clave_fecha(d: str):
    try:
        dd, mm, aa = d.split("-")
        return (int(aa), int(mm), int(dd))
    except ValueError:
        return (0, 0, 0)


def _item(e: dict) -> dict:
    return {"id": e["id"], "fecha": e["fecha"], "grupo": e["grupo"], "titulo": e["titulo"],
            "resultado": e["resultado"], "url": _cita(e["id"])["url"]}


def buscar(mensaje: str, fecha: Optional[str]) -> Optional[dict]:
    todas = _indice_titulos()
    props = [e for e in todas if e["fecha"] == fecha] if fecha else todas
    if fecha and not props:
        return {"tipo": "nada", "motivo": f"El grafo no tiene ninguna proposición del pleno del {fecha}."}
    ws = palabras(mensaje)
    if not ws:
        if fecha and len(props) == 1:
            return {"tipo": "uno", "id": props[0]["id"]}
        if fecha:
            props = sorted(props, key=lambda e: e["num"])
            return {"tipo": "varios", "titulo": f"Proposiciones del pleno del {fecha}", "items": [_item(e) for e in props]}
        return None
    peso = {}
    for w in set(ws):
        rx = re.compile(r"\b" + re.escape(raiz(w)))
        df = sum(1 for e in todas if rx.search(e["buscable"]))
        peso[w] = (rx, math.log((len(todas) + 1) / (df + 1)) if df else 0.0)
    puntos = sorted(((sum(p for rx, p in peso.values() if rx.search(e["buscable"])), e) for e in props),
                    key=lambda x: -x[0])
    puntos = [(s, e) for s, e in puntos if s > 0]
    if not puntos:
        if fecha:
            props = sorted(props, key=lambda e: e["num"])
            return {"tipo": "varios", "titulo": f"Proposiciones del pleno del {fecha}",
                    "nota": f"Ninguna proposición de ese pleno menciona «{' '.join(ws)}». Estas son todas las del día.",
                    "items": [_item(e) for e in props]}
        return {"tipo": "nada", "motivo": "No he encontrado ninguna proposición con esas palabras en el grafo."}
    mejor = puntos[0][0]
    empatadas = [e for s, e in puntos if s >= mejor - 1e-9]
    if len(empatadas) == 1:
        return {"tipo": "uno", "id": empatadas[0]["id"]}
    empatadas.sort(key=lambda e: _clave_fecha(e["fecha"]), reverse=True)
    return {"tipo": "varios", "titulo": "Proposiciones que encajan con la petición", "items": [_item(e) for e in empatadas]}


# ---------------------------------------------------------------------------
# Ficha y conexiones
# ---------------------------------------------------------------------------

_FREQ: Optional[Counter] = None


def precargar():
    # índices que la primera ficha o el primer listado construirían sobre la marcha
    _indice_titulos()
    _frecuencias()
    try:
        listar("¿Qué proposiciones sobre vivienda ha habido?")
    except Exception as e:
        print(f"[!] Precarga del listado del grafo: {type(e).__name__}: {e}", flush=True)


def _frecuencias() -> Counter:
    global _FREQ
    if _FREQ is None:
        g = _load_graph()
        _FREQ = Counter()
        for pred in ("menciona", "enBarrio"):
            for _, o in g.subject_objects(URIRef(BO + pred)):
                _FREQ[str(o)] += 1
    return _FREQ


def ficha(uri: str) -> dict:
    v = f"VALUES ?p {{ <{uri}> }}"
    consultas = []

    q1 = f"""SELECT ?pred ?o ?etiqueta WHERE {{ {v}
  ?p ?pred ?o .
  OPTIONAL {{ ?o rdfs:label ?l1 }} OPTIONAL {{ ?o skos:prefLabel ?l2 }}
  BIND(COALESCE(?l1, ?l2) AS ?etiqueta) }}"""
    consultas.append(("Datos de la proposición", q1))
    datos = defaultdict(list)
    for r in _sel(q1):
        datos[_local(r["pred"])].append((r["o"], r.get("etiqueta")))

    def uno(pred):
        return str(datos[pred][0][0]) if datos.get(pred) else ""

    def etiquetas(pred):
        return sorted({str(e or _local(o)) for o, e in datos.get(pred, [])})

    q2 = f"""SELECT ?tema ?padre WHERE {{ {v}
  ?p bo:trataSobre ?t . ?t skos:prefLabel ?tema .
  OPTIONAL {{ ?t skos:broader ?b . ?b skos:prefLabel ?padre }} }}"""
    q3 = f"""SELECT ?tema WHERE {{ {v}
  ?p bo:trataTemaAmplio ?t . FILTER NOT EXISTS {{ ?p bo:trataSobre ?t }}
  ?t skos:prefLabel ?tema }}"""
    q4 = f"""SELECT ?orden ?etiqueta ?nombre ?grupo ?postura ?resumen WHERE {{ {v}
  ?i bo:intervencionEn ?p ; bo:ordenIntervencion ?orden .
  OPTIONAL {{ ?i bo:oradorEtiqueta ?etiqueta }} OPTIONAL {{ ?i bo:orador ?c . ?c rdfs:label ?nombre }}
  OPTIONAL {{ ?i bo:grupoOrador ?g . ?g rdfs:label ?grupo }}
  OPTIONAL {{ ?i bo:posturaIntervencion ?postura }} OPTIONAL {{ ?i bo:resumenIntervencion ?resumen }}
}} ORDER BY ?orden"""
    q5 = f"""SELECT ?grupo ?tipo ?resultado ?resumen WHERE {{ {v}
  ?p bo:tieneEnmienda ?e .
  OPTIONAL {{ ?e bo:enmiendaPor ?g . ?g rdfs:label ?grupo }} OPTIONAL {{ ?e bo:tipoEnmienda ?tipo }}
  OPTIONAL {{ ?e bo:resultadoEnmienda ?resultado }} OPTIONAL {{ ?e bo:resumenEnmienda ?resumen }} }}"""
    q6 = f"""SELECT ?sentido ?nombre WHERE {{ {v}
  {{ ?p bo:concejalVotoAFavor ?c . BIND("a favor" AS ?sentido) }}
  UNION {{ ?p bo:concejalVotoEnContra ?c . BIND("en contra" AS ?sentido) }}
  UNION {{ ?p bo:concejalVotoAbstencion ?c . BIND("abstención" AS ?sentido) }}
  ?c rdfs:label ?nombre }}"""
    for nombre, q in (("Temas y su jerarquía (SKOS)", q2), ("Temas añadidos por el razonador", q3),
                      ("Intervenciones", q4), ("Enmiendas", q5), ("Voto de cada concejal", q6)):
        consultas.append((nombre, q))
    temas, inferidos, interv, enm, nominal = (_sel(q) for q in (q2, q3, q4, q5, q6))

    # --- texto de la ficha ---
    resumen = _v(uno("resumen")) or _v(uno("tituloTopic"))
    fecha = uno("fecha")
    grupo = (", ".join(e for e in etiquetas("presentadaPor") if e != "Desconocido")
             or ", ".join(etiquetas("presentadaPorParticular")) or "—")
    titulo = _titulo(resumen, 300)   # cabecera de la ficha: más larga que en los listados
    out = [f"### {titulo}", ""]
    linea = f"**{fecha}**"
    if datos.get("enLegislatura"):
        linea += f" ({etiquetas('enLegislatura')[0].lower()})"
    linea += f" · Presenta: **{grupo}** · Resultado: **{_resultado(uno('tieneResultado'))}**"
    out.append(linea)
    tipo = _TIPOS.get(uno("tipoPunto"))
    firmantes = etiquetas("proponePersona")
    extra = []
    if tipo:
        extra.append(tipo)
    if firmantes:
        extra.append("firman: " + ", ".join(firmantes))
    if extra:
        out.append("*" + " · ".join(extra) + "*")
    if resumen and len(resumen) > len(titulo) + 5:
        out += ["", f"**Qué se propone:** {re.sub(chr(10), ' ', resumen).strip()}"]

    # temas: los directos, con su tema padre, y los que añade el razonador
    if temas:
        directos = []
        for r in temas:
            t = r["tema"]
            if _v(r.get("padre")) and r["padre"] != t:
                directos.append(f"{t} (dentro de {r['padre']})")
            else:
                directos.append(t)
        out += ["", "**Temas:** " + "; ".join(sorted(set(directos)))]
        if inferidos:
            out.append("**Temas añadidos por el razonador OWL** (por la jerarquía de temas): "
                       + ", ".join(sorted({r['tema'] for r in inferidos})))

    lugares = etiquetas("enBarrio")
    distritos = etiquetas("enDistrito")
    if lugares or distritos:
        out.append("**Lugares:** " + ", ".join(lugares) + (f" ({', '.join(distritos)})" if distritos else ""))
    entidades = [e for e in etiquetas("menciona") if e not in lugares]
    if entidades:
        out.append("**Entidades mencionadas:** " + ", ".join(entidades[:15]))
    if datos.get("importe"):
        imp = uno("importe")
        ben = uno("beneficiario")
        out.append(f"**Importe:** {imp} €" + (f" · beneficiario: {ben}" if ben else ""))

    if enm:
        out += ["", "**Enmiendas**"]
        for r in enm:
            res = _v(r.get("resultado")).replace("_", " ")
            out.append(f"- {_grupo(r.get('grupo'))} ({_v(r.get('tipo')) or 'enmienda'}{', ' + res if res else ''}): "
                       f"{_completo(_v(r.get('resumen')))}")

    if interv:
        out += ["", "**Quién intervino**"]
        for r in interv:
            quien = _v(r.get("nombre")) or _v(r.get("etiqueta")).title()
            postura = _POSTURAS.get(_v(r.get("postura")), _v(r.get("postura")))
            out.append(f"- **{quien}** ({_grupo(r.get('grupo'))}), {postura}: {_completo(_v(r.get('resumen')))}")

    # votación: por grupo y, si consta, por concejal
    fav, con, abs_ = etiquetas("votoAFavorDe"), etiquetas("votoEnContraDe"), etiquetas("seAbstuvo")
    if fav or con or abs_ or datos.get("votoTexto"):
        out += ["", "**Votación**"]
        if uno("votoTexto"):
            out.append(f"- Acta: {_corta(uno('votoTexto'), 300)}")
        if fav or con or abs_:
            out.append(f"- Por grupo: a favor {', '.join(fav) or '—'} · en contra {', '.join(con) or '—'}"
                       f" · abstención {', '.join(abs_) or '—'}")
        if nominal:
            por = defaultdict(list)
            for r in nominal:
                por[r["sentido"]].append(r["nombre"])
            partes = [f"{s} ({len(por[s])}): {', '.join(sorted(por[s]))}" for s in ("a favor", "en contra", "abstención") if por[s]]
            out.append("- Por concejal: " + " · ".join(partes))

    cita = _cita(uri)
    if cita["url"]:
        out += ["", f"📄 *Fuente:* [Ver PDF - Acta {fecha} (Pág. {cita['pagina']})]({cita['url']})"]

    # --- conexiones ---
    conexiones, texto_con, q7 = _conexiones(uri, datos)
    if q7:
        consultas.append(("Conexiones (barrio o entidad compartidos)", q7))
    out += texto_con

    sparql = "\n\n".join(f"# {n}\n{q.strip()}" for n, q in consultas)
    return {"markdown": "\n".join(out), "sparql": sparql, "conexiones": conexiones}


def _conexiones(uri: str, datos) -> tuple:
    freq = _frecuencias()
    nodos = {}
    for pred, tipo in (("enBarrio", "barrio"), ("menciona", "entidad")):
        for o, etq in datos.get(pred, []):
            o = str(o)
            if 1 < freq.get(o, 0) <= MAX_PROPS_ENTIDAD:
                # un barrio también aparece como entidad: cuenta una vez, como barrio
                clave = norm(str(etq or _local(o)))
                if clave not in {norm(n["etiqueta"]) for n in nodos.values()} or tipo == "barrio":
                    nodos[o] = {"tipo": tipo, "etiqueta": str(etq or _local(o)), "freq": freq[o]}
    if not nodos:
        return [], [], ""
    valores = " ".join(f"<{o}>" for o in nodos)
    q7 = f"""SELECT ?q ?x ?fecha ?d ?resumen ?grupo ?resultado WHERE {{
  VALUES ?x {{ {valores} }}
  {{ ?q bo:menciona ?x }} UNION {{ ?q bo:enBarrio ?x }}
  FILTER(?q != <{uri}>)
  ?q a bo:Proposicion ; bo:fecha ?fecha ; bo:fechaISO ?d .
  OPTIONAL {{ ?q bo:resumen ?resumen }} OPTIONAL {{ ?q bo:presentadaPor ?g . ?g rdfs:label ?grupo }}
  OPTIONAL {{ ?q bo:tieneResultado ?resultado }} }}"""
    rows = _sel(q7)
    por_q: Dict[str, dict] = {}
    for r in rows:
        e = por_q.setdefault(r["q"], {"id": r["q"], "fecha": r["fecha"], "d": r.get("d", ""),
                                      "titulo": _titulo(_v(r.get("resumen"))), "grupo": _grupo(r.get("grupo")),
                                      "resultado": _resultado(_v(r.get("resultado"))), "via": set()})
        e["via"].add(r["x"])
    # más peso a lo que conecta pocas proposiciones (una calle concreta frente a un barrio grande)
    for e in por_q.values():
        e["peso"] = sum(1.0 / math.log(nodos[x]["freq"] + 1) for x in e["via"])
    top = sorted(por_q.values(), key=lambda e: (-e["peso"], e["d"]), reverse=False)[:6]
    top.sort(key=lambda e: e["d"])

    texto = ["", "---", "#### Conexiones en el grafo"]
    # la entidad o el barrio más concreto, con su recorrido en el tiempo
    mas_concreto = min(nodos, key=lambda o: nodos[o]["freq"])
    fechas = sorted((r["d"], r["fecha"]) for r in rows if r["x"] == mas_concreto)
    n_otras = len({r["q"] for r in rows if r["x"] == mas_concreto})
    if fechas:
        a1, a2 = fechas[0][1][-4:], fechas[-1][1][-4:]
        texto.append(f"**{nodos[mas_concreto]['etiqueta']}** aparece en {n_otras} "
                     f"{'proposiciones' if n_otras != 1 else 'proposición'} más del Pleno, "
                     + (f"en {a1}." if a1 == a2 else f"entre {a1} y {a2}."))
    texto.append("Proposiciones relacionadas (por barrio o entidad en común):")
    for e in top:
        via = ", ".join(sorted(nodos[x]["etiqueta"] for x in e["via"]))
        texto.append(f"- {e['fecha']} · {e['grupo']} · {e['titulo']} · *{e['resultado']}* — en común: {via}")
    conexiones = [{"id": e["id"], "etiqueta": f"{e['fecha']} · {_corta(e['titulo'], 40)}"} for e in top]
    return conexiones, texto, q7
