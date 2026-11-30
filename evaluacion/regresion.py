# -*- coding: utf-8 -*-
import sys, os, io, time, json, glob, hashlib

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
sys.path.insert(0, ROOT)

RETRIES = 3


# ---------------------------------------------------------------------------
# Punto de control: cada caso se guarda al terminarlo, así que si se corta
# (Ctrl+C, apagado) relanzar el mismo comando sigue donde se quedó. Solo se
# reaprovecha si el código no ha cambiado; se borra al acabar la batería.
# `--reiniciar` lo ignora.
# ---------------------------------------------------------------------------
def _huella():
    ficheros = ["evaluacion/regresion.py", "datos/grafo/bilbao_reasoned.ttl"]
    ficheros += sorted(glob.glob("comun/*.py") + glob.glob("vectorial/*.py") + glob.glob("grafo/consulta/*.py"))
    h = hashlib.sha256()
    for f in ficheros:
        if os.path.exists(f):
            with open(f, "rb") as fh:
                h.update(f.encode() + fh.read())
    return h.hexdigest()[:16]


class Checkpoint:
    def __init__(self, bateria):
        self.path = os.path.join(HERE, f".regression_{bateria}.json")
        self.huella = _huella()
        self.casos = {}
        if "--reiniciar" not in sys.argv and os.path.exists(self.path):
            try:
                with open(self.path, encoding="utf-8") as f:
                    d = json.load(f)
                if d.get("huella") == self.huella:
                    self.casos = d["casos"]
                    print(f"  (reanudando: {len(self.casos)} casos ya hechos)")
            except (ValueError, KeyError):
                pass

    def guardar(self, q, ok, tries, detail):
        self.casos[q] = {"ok": ok, "tries": tries, "detail": detail}
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"huella": self.huella, "casos": self.casos}, f, ensure_ascii=False, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    def terminar(self):
        if os.path.exists(self.path):
            os.remove(self.path)


def _informe(ok, tries, detail, q):
    extra = f" (reintentos: {tries})" if ok and tries > 1 else ""
    print(f"  [{'PASA' if ok else 'FALLA'}]{extra} {q[:62]}")
    if not ok:
        print(f"         -> {detail}")


# todos los valores de todas las filas, como strings
def _flat(rows):
    out = []
    for r in rows or []:
        out += [str(v) for v in (r.values() if isinstance(r, dict) else r)]
    return out


# ---------------------------------------------------------------------------
# GraphRAG — se comprueba `rows` (resultado del SPARQL), no la narración.
# `expect`: valores que DEBEN aparecer en las filas.
# `forbid`: valores que NO deben aparecer (típicamente la cifra de un error conocido).
# `top`: si es ranking, el primer valor de la primera fila.
# ---------------------------------------------------------------------------
#
# Los valores esperados son los del grafo actual (datos/grafo/bilbao_reasoned.ttl),
# calculados con consultas SPARQL escritas a mano y contrastados con las actas en
# PDF en los casos dudosos. Si se reconstruye el grafo (más proposiciones
# recuperadas, resultados corregidos), hay que recalcularlos de la misma forma:
# un cambio en la cifra esperada debe explicarse por un cambio en los datos, no
# por la respuesta del sistema.
GRAPH_CASES = [
    dict(q="¿Cuántas proposiciones sobre movilidad y transporte se presentaron en 2019?",
         expect=[], forbid=["0"], answer_has="2019"),  # 18 (trataSobre) o 24 (rollup); solo exigimos que NO dé 0
    dict(q="¿Cuántas proposiciones presentó el Partido Popular en 2015 y cuántas se aprobaron?",
         expect=["38", "11"], forbid=[]),
    dict(q="¿Cuántas proposiciones sobre euskera se han rechazado en total?",
         expect=["2"], forbid=["55", "4"]),
    dict(q="¿Qué tres grupos han presentado más proposiciones sobre medio ambiente?",
         expect=["EH BILDU"]),  # PP y EH BILDU empatan a 60: sin "top" fijo, el orden entre empatados es válido en cualquier sentido
    dict(q="¿En qué año se presentaron más proposiciones sobre seguridad?",
         expect=["2008", "22"], forbid=["36"]),
    dict(q="¿Cuántas proposiciones se rechazaron en 2021?",
         expect=["15"], forbid=[]),
    dict(q="¿Qué grupo ha presentado más proposiciones sobre educación?",
         expect=["PP", "25"], top="PP"),
    dict(q="¿Cuántas proposiciones sobre presupuestos y fiscalidad se han presentado en total, incluyendo subtemas?",
         expect=["523"], forbid=["0", "733"]),
    dict(q="¿Cuántas proposiciones sobre vivienda ha presentado cada grupo?",
         expect=["EH BILDU", "51"], top="EH BILDU"),
    dict(q="¿Cuántas proposiciones aprobó EH Bildu sobre vivienda?",
         expect=["3"], forbid=[]),
    dict(q="¿Cuántas proposiciones hay en total en el grafo?",
         expect=["2702"], forbid=["3923", "3422", "2730"]),
    # --- patrones analíticos ---
    dict(q="¿Cuántas proposiciones sobre desahucios se han presentado?",
         expect=["15"], forbid=[]),
    dict(q="¿En qué año se rechazaron más proposiciones en el Pleno de Bilbao?",
         expect=["2018", "45"], forbid=[]),
    dict(q="¿Cuántas proposiciones sobre movilidad ha presentado EH Bildu y cuántas se han rechazado?",
         expect=["109", "8"], forbid=["122"]),  # no cuenta la resolución de enmiendas del 28-12-2023 (es del gobierno)
    dict(q="¿Qué porcentaje de las proposiciones sobre vivienda se han aprobado?",
         expect=["170"], forbid=["0", "200"]),  # el total del tema es lo estable; el % lo calcula el LLM y varía
    dict(q="¿Qué grupo tiene mejor tasa de aprobación de sus proposiciones, EH Bildu o el PP?",
         expect=["543", "45", "806", "122"], forbid=["646", "978"]),
    dict(q="¿Cuántas proposiciones conjuntas entre varios grupos ha habido?",
         graceful=True),  # el grafo no lo distingue -> debe degradar sin romper
    # --- capa de personas / enmiendas ---
    dict(q="¿Qué concejal o concejala ha presentado (firmado) más proposiciones?",
         expect=["Cristina Ruiz Bujedo", "78"], top="Cristina Ruiz Bujedo"),
    dict(q="¿En cuántos debates del Pleno ha intervenido Xabier Otxandiano?",
         expect=["68"], forbid=["0"]),
    dict(q="¿Cuántas enmiendas ha presentado el Partido Popular en total?",
         expect=["31"], forbid=["936"]),
    dict(q="¿Quién ha sido alcalde de Bilbao en el periodo de las actas?",
         expect=["Juan Maria Aburto Rique"], forbid=[]),
    # --- capa determinista de voto (parseado del acta) ---
    dict(q="¿Qué concejal o concejala ha votado más veces en contra de las proposiciones?",
         expect=["Yolanda Diez Saiz"], top="Yolanda Diez Saiz"),
]


def run_graph():
    from grafo.consulta.respuesta import graph_answer
    passed = 0
    cp = Checkpoint("graph")
    for c in GRAPH_CASES:
        if c["q"] in cp.casos:
            h = cp.casos[c["q"]]
            passed += h["ok"]
            _informe(h["ok"], h["tries"], h["detail"], c["q"])
            continue
        ok, detail, tries = False, "", 0
        for attempt in range(RETRIES):
            tries = attempt + 1
            try:
                res = graph_answer(c["q"], verbose=False)
                if c.get("graceful"):
                    # solo exige que no reviente y dé una respuesta no vacía
                    ok = bool((res.get("answer") or "").strip())
                    detail = "respuesta vacía" if not ok else ""
                    if ok:
                        break
                    continue
                vals = _flat(res["rows"])
                miss = [e for e in c.get("expect", []) if e not in vals]
                bad = [f for f in c.get("forbid", []) if f in vals]
                top_ok = True
                if c.get("top"):
                    first = res["rows"][0] if res["rows"] else {}
                    fv = list(first.values()) if isinstance(first, dict) else list(first)
                    top_ok = any(c["top"] in str(x) for x in fv)
                ans_ok = (c["answer_has"].lower() in (res.get("answer") or "").lower()) if c.get("answer_has") else True
                if not miss and not bad and top_ok and ans_ok:
                    ok = True
                    break
                detail = f"faltan={miss} prohibidos={bad} top_ok={top_ok} answer_has_ok={ans_ok} filas={res['rows'][:3]}"
            except Exception as e:
                detail = f"EXCEPCION {type(e).__name__}: {e}"
        passed += ok
        _informe(ok, tries, detail, c["q"])
        cp.guardar(c["q"], ok, tries, detail)
    cp.terminar()
    print(f"\nGraphRAG: {passed}/{len(GRAPH_CASES)}")
    return passed, len(GRAPH_CASES)


# ---------------------------------------------------------------------------
# RAG vectorial — se comprueba la RECUPERACIÓN: qué plenos entran al contexto.
# `expect_dates`: al menos uno de estos plenos debe estar entre los docs finales.
# `min_dates`: nº mínimo de plenos distintos recuperados (0 = solo "no vacío").
# `must_not_be_empty`: el contexto no puede quedar vacío (falso "no encontrado").
# ---------------------------------------------------------------------------
VECTOR_CASES = [
    dict(q="¿Qué se dijo sobre la estabilización y la OPE del empleo público municipal del Ayuntamiento de Bilbao?",
         blob_has="estabiliza", must_not_be_empty=True),
    dict(q="¿Qué iniciativas ha habido sobre las bibliotecas municipales y los equipamientos culturales de barrio?",
         blob_has="biblioteca", min_dates=3, must_not_be_empty=True),
    dict(q="¿Qué propuestas se han hecho sobre la situación de las personas sin hogar en Bilbao?",
         blob_has="sin hogar", min_dates=3, must_not_be_empty=True),
    dict(q="¿Qué se ha debatido sobre la memoria de las víctimas del terrorismo en el Pleno de Bilbao?",
         blob_has="terrorismo", expect_dates=["31-01-2019", "30-06-2022", "24-11-2015", "26-09-2019"],
         must_not_be_empty=True),
    dict(q="¿Qué se debatió sobre el tranvía en Bilbao?",
         blob_has="tranv", min_dates=3, must_not_be_empty=True),
    dict(q="¿Qué propuso el Partido Popular sobre aparcamientos?",
         blob_has="aparcamiento", min_dates=2, must_not_be_empty=True),
    dict(q="¿Qué ocurrió en el pleno del 26-01-2023?",
         expect_dates=["26-01-2023"], must_not_be_empty=True),
    dict(q="¿Qué se debatió sobre los desahucios en Bilbao?",
         blob_has="desahuci", must_not_be_empty=True),
    dict(q="¿Qué propuestas sobre vivienda social ha habido?",
         blob_has="vivienda", min_dates=5, must_not_be_empty=True),
    # --- subtema sin canónico propio + años recientes ---
    dict(q="¿Qué se ha debatido sobre la calidad del aire y la Zona de Bajas Emisiones en Bilbao?",
         blob_has="emisiones", min_dates=4, must_not_be_empty=True,
         # al menos un pleno reciente (>=2019), no solo contenido anterior a 2016
         recent_date=2019),
    dict(q="¿Qué iniciativas ha habido sobre la peatonalización de calles en Bilbao?",
         min_dates=4, must_not_be_empty=True),
    # --- mención única de un nombre propio (empresa) ---
    dict(q="¿Qué se ha dicho sobre la empresa Tubacex en el Pleno de Bilbao?",
         expect_dates=["27-05-2021"], blob_has="tubacex", must_not_be_empty=True),
    dict(q="¿Qué se ha debatido sobre Petronor en Bilbao?",
         blob_has="petronor", min_dates=2, must_not_be_empty=True),
]


def run_vector():
    from comun.rutas import CHROMA_PATH
    from vectorial.pipeline import RAGPipeline
    from langchain_chroma import Chroma
    rag = RAGPipeline()
    rag.vector_store = Chroma(persist_directory=CHROMA_PATH, embedding_function=rag.embeddings)
    passed = 0
    cp = Checkpoint("vector")
    for i, c in enumerate(VECTOR_CASES):
        if c["q"] in cp.casos:
            h = cp.casos[c["q"]]
            passed += h["ok"]
            _informe(h["ok"], h["tries"], h["detail"], c["q"])
            continue
        ok, problems, tries = False, [], 0
        for attempt in range(RETRIES):
            tries = attempt + 1
            # La recuperación tiene un paso con LLM (MultiQuery) no determinista;
            # y la trial key de Cohere son 10 llamadas/min -> pausa entre casos.
            if i or attempt:
                time.sleep(8)
            try:
                cand, exact = rag._retrieve_and_rank(c["q"], k=80)
                docs = rag._select_final_docs(cand, c["q"], exact)
                dates = sorted({d.metadata.get("date", "") for d in docs if d.metadata.get("date")})
                blob = " ".join(d.page_content.lower() for d in docs)
                problems = []
                if c.get("must_not_be_empty") and not docs:
                    problems.append("contexto VACIO")
                if c.get("expect_dates") and not any(x in dates for x in c["expect_dates"]):
                    problems.append(f"ninguno de {c['expect_dates']} en {dates[:8]}")
                if c.get("min_dates") and len(dates) < c["min_dates"]:
                    problems.append(f"{len(dates)} plenos < {c['min_dates']}")
                if c.get("blob_has") and c["blob_has"].lower() not in blob:
                    problems.append(f"'{c['blob_has']}' no aparece en el contexto")
                if c.get("recent_date"):
                    years = [int(d[-4:]) for d in dates if len(d) >= 4 and d[-4:].isdigit()]
                    if not any(y >= c["recent_date"] for y in years):
                        problems.append(f"ningún pleno >= {c['recent_date']} (años: {sorted(years)})")
                if not problems:
                    ok = True
                    break
            except Exception as e:
                problems = [f"EXCEPCION {type(e).__name__}: {e}"]
        passed += ok
        _informe(ok, tries, " ; ".join(problems), c["q"])
        cp.guardar(c["q"], ok, tries, " ; ".join(problems))
    cp.terminar()
    print(f"\nRAG vectorial: {passed}/{len(VECTOR_CASES)}")
    return passed, len(VECTOR_CASES)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    which = args[0] if args else "all"
    t0 = time.time()
    tot_p = tot_n = 0
    if which in ("all", "graph"):
        print("=== GraphRAG ===")
        p, n = run_graph(); tot_p += p; tot_n += n
    if which in ("all", "vector"):
        print("\n=== RAG vectorial ===")
        p, n = run_vector(); tot_p += p; tot_n += n
    print(f"\n{'='*60}\nTOTAL: {tot_p}/{tot_n}   ({time.time()-t0:.0f}s)")
    sys.exit(0 if tot_p == tot_n else 1)
