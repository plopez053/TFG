"""
Interfaz Chainlit del chatbot de las actas del Pleno de Bilbao.

  1. Arranque: parche de sniffio, ruta /acta para servir los PDF y precarga de los motores
  2. Configuración del chat: perfiles, preguntas de ejemplo e inicio de sesión
  3. Respuesta a cada mensaje, según el perfil: RAG vectorial o GraphRAG
  4. Listados de proposiciones y resumen (vectorial) o ficha (grafo) de una de ellas
"""
import sys
import os
import asyncio
import re
import threading

# Python 3.14 + sniffio: current_task() devuelve None en algunos contextos ASGI
# aunque haya un bucle en marcha, y anyio lanza NoEventLoopError
import sniffio as _sniffio
from sniffio import AsyncLibraryNotFoundError as _AsyncLibraryNotFoundError
_orig_detect = _sniffio.current_async_library


def _patched_detect():
    try:
        return _orig_detect()
    except _AsyncLibraryNotFoundError:
        try:
            asyncio.get_running_loop()
            return "asyncio"
        except RuntimeError:
            raise _AsyncLibraryNotFoundError("unknown async library, or not in async context")


_sniffio.current_async_library = _patched_detect

# raíz del proyecto en el path para importar comun/, vectorial/ y grafo/
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chainlit as cl  # noqa: E402
from chainlit.server import app as _fastapi_app  # noqa: E402
from fastapi import HTTPException  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from comun.rutas import DATA_PATH  # noqa: E402
from vectorial.generacion import componer_respuesta  # noqa: E402
from vectorial.pipeline import get_rag  # noqa: E402
from grafo.consulta.recursos import _load_graph as _load_rdf_graph  # noqa: E402
from grafo.consulta.respuesta import graph_answer as _graph_answer  # noqa: E402
from comun import intencion  # noqa: E402
from vectorial import listado as listado_vec  # noqa: E402
from grafo.consulta import ficha as ficha_grafo  # noqa: E402

PERFIL_VECTORIAL = "RAG Vectorial"
PERFIL_GRAPHRAG = "GraphRAG (SPARQL)"


# =============================================================================
# 1. Arranque
# =============================================================================

# Sirve los PDF de las actas para enlazarlos con un hipervínculo normal (se
# abren en otra pestaña y saltan a la página con #page=N). El nombre se sanea
# para impedir path traversal (../).
@_fastapi_app.get("/acta/{year}/{filename}")
async def servir_acta(year: str, filename: str):
    filename = os.path.basename(filename)
    if not re.match(r"^\d{4}$", year):
        raise HTTPException(status_code=400, detail="Año no válido")
    path = os.path.join(DATA_PATH, year, filename)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Acta no encontrada")
    return FileResponse(path, media_type="application/pdf")


# Chainlit registra antes una ruta comodín que sirve la aplicación para
# cualquier URL; se pone /acta la primera para que tenga prioridad.
_ruta_acta = _fastapi_app.router.routes.pop()
_fastapi_app.router.routes.insert(0, _ruta_acta)

print("[*] Pre-cargando el motor RAG vectorial...")
_rag = get_rag()
print("[+] Motor RAG vectorial listo.")

print("[*] Pre-cargando el grafo RDF (GraphRAG)...")
_load_rdf_graph()
print("[+] Grafo RDF listo.")

# índices de los listados, en segundo plano: no retrasan el arranque
listado_vec.precargar(_rag)
threading.Thread(target=ficha_grafo.precargar, daemon=True).start()


# =============================================================================
# 2. Configuración del chat
# =============================================================================

# Preguntas de ejemplo de cada perfil. Van dentro de cada cl.ChatProfile
# porque en Chainlit 2.x la función de @cl.set_starters no recibe el perfil.
STARTERS_GRAPHRAG = [
    cl.Starter(
        label="Vivienda: propuestas por grupo",
        message="¿Cuántas proposiciones sobre vivienda ha presentado cada grupo?",
    ),
    cl.Starter(
        label="Grandes tenedores: detalle",
        message="Hazme el detalle de la propuesta sobre los grandes tenedores del 29-01-2026",
    ),
    cl.Starter(
        label="Servicios sociales por grupo",
        message="¿Cuántas proposiciones sobre servicios sociales ha presentado cada grupo?",
    ),
    cl.Starter(
        label="Personas mayores por grupo",
        message="¿Cuántas proposiciones sobre personas mayores ha presentado cada grupo?",
    ),
    cl.Starter(
        label="Comercio: propuestas por grupo",
        message="¿Cuántas proposiciones sobre comercio ha presentado cada grupo?",
    ),
    cl.Starter(
        label="Hostelería: propuestas por grupo",
        message="¿Cuántas proposiciones sobre hostelería ha presentado cada grupo?",
    ),
    cl.Starter(
        label="Detalle de una propuesta",
        message="Hazme la ficha de la propuesta sobre Betolaza del 31-10-2013",
    ),
]

STARTERS_VECTORIAL = [
    cl.Starter(
        label="Pleno del 29-01-2026",
        message="¿Qué ocurrió en el pleno del 29-01-2026?",
    ),
    cl.Starter(
        label="Grandes tenedores: propuesta y votación",
        message="¿Qué propuso EH Bildu sobre los grandes tenedores el 29-01-2026 y cómo se votó?",
    ),
    cl.Starter(
        label="Un pleno concreto",
        message="¿Qué ocurrió en el pleno del 26-01-2023?",
    ),
    cl.Starter(
        label="Propuestas sobre vivienda",
        message="¿Qué propuestas sobre vivienda ha habido?",
    ),
    cl.Starter(
        label="Grandes tenedores, en cifras",
        message="Hazme un resumen de la propuesta sobre los grandes tenedores del 29-01-2026",
    ),
    cl.Starter(
        label="Argumentos sobre vivienda",
        message="¿Qué argumentos han dado los distintos grupos políticos en los debates sobre vivienda social?",
    ),
    cl.Starter(
        label="Datos sobre la vivienda",
        message="¿Qué datos sobre la situación de la vivienda en Bilbao se han dado en el Pleno?",
    ),
]


@cl.set_chat_profiles
async def set_chat_profiles():
    return [
        cl.ChatProfile(
            name=PERFIL_VECTORIAL,
            markdown_description=(
                "Busca en el texto de las actas.\n\n"
                "Mejor para preguntas abiertas: qué se debatió, propuestas y argumentos."
            ),
            starters=STARTERS_VECTORIAL,
        ),
        cl.ChatProfile(
            name=PERFIL_GRAPHRAG,
            markdown_description=(
                "Consulta el grafo de proposiciones.\n\n"
                "Mejor para números: cuántas proposiciones, rankings por grupo, tema o año."
            ),
            starters=STARTERS_GRAPHRAG,
        ),
    ]


@cl.on_chat_start
async def on_chat_start():
    profile = cl.user_session.get("chat_profile")
    cl.user_session.set("rag", _rag)
    modo = "graphrag" if profile == PERFIL_GRAPHRAG else "vectorial"
    cl.user_session.set("mode", modo)


# =============================================================================
# 3. Respuesta a cada mensaje
# =============================================================================

@cl.on_message
async def on_message(message: cl.Message):
    question = message.content.strip()
    if not question:
        return
    modo = cl.user_session.get("mode")
    if await responder_listados(question, modo):
        return
    if modo == "graphrag":
        await responder_graphrag(question)
    else:
        await responder_vectorial(question, cl.user_session.get("rag"))


# RAG vectorial: recuperación -> LLM -> fuentes bajo cada bloque
async def responder_vectorial(question: str, rag):
    async with cl.Step(name="Buscando en las actas") as step:
        ctx = await asyncio.to_thread(rag.retrieve_context, question)
        step.output = "Búsqueda completada."

    if not ctx["context"].strip():
        await cl.Message(
            content="Lo siento, no he encontrado información relevante en las actas para esta pregunta. Prueba a reformularla."
        ).send()
        return

    async with cl.Step(name="Redactando la crónica"):
        respuesta = await rag.ainvoke_llm(rag.build_answer_prompt(ctx))
        answer_text = respuesta.content if hasattr(respuesta, "content") else str(respuesta)

    async with cl.Step(name="Localizando fuentes en los PDFs"):
        answer = await asyncio.to_thread(componer_respuesta, answer_text, ctx)

    await cl.Message(content=answer).send()


# GraphRAG: el LLM genera una consulta SPARQL, se ejecuta sobre el grafo y se narra
async def responder_graphrag(question: str):
    async with cl.Step(name="Generando consulta SPARQL") as step:
        try:
            result = await asyncio.to_thread(_graph_answer, question, False)
            sparql_txt = result["sparql"]
            rows = result["rows"]
            n = len(rows)
            step.output = f"**{n} fila{'s' if n != 1 else ''} devuelta{'s' if n != 1 else ''}**"
        except Exception as exc:
            step.output = f"Error al ejecutar SPARQL: {exc}"
            await cl.Message(
                content=f"No se pudo generar una consulta válida para esta pregunta.\n\n*Error: {exc}*"
            ).send()
            return

    # la consulta SPARQL exacta, en el panel lateral
    sparql_element = cl.Text(
        name="Consulta SPARQL generada",
        content=f"```sparql\n{sparql_txt}\n```\n*{n} filas devueltas*",
        display="side",
    )
    await cl.Message(content=result.get("answer", "(sin respuesta)"), elements=[sparql_element]).send()



# =============================================================================
# 4. Listados y detalle de una proposición
# =============================================================================
# Una pregunta general sobre un tema ("¿qué propuestas sobre vivienda ha
# habido?") lista todas las proposiciones, de 25 en 25. Después se elige una
# por su número o pidiéndola ("resumen de la propuesta sobre X del 26-01-2023").
# En el vectorial se resume su debate (cifras, posturas, enmiendas); en el
# grafo se muestra su ficha y sus conexiones. Los demás mensajes los responde
# el sistema del perfil.

# devuelve True si el mensaje era de listados y ya está respondido
async def responder_listados(question: str, modo: str) -> bool:
    actual = cl.user_session.get("listado")
    n = intencion.numero_elegido(question)
    if n is not None and actual:
        if 1 <= n <= len(actual["items"]):
            await mostrar_detalle(modo, actual["items"][n - 1]["id"])
        else:
            await cl.Message(content=f"La lista tiene {len(actual['items'])} proposiciones: "
                                     f"elige un número entre 1 y {len(actual['items'])}.").send()
        return True

    if intencion.pide_resumen(question):
        fecha = intencion.fecha_en(question)
        async with cl.Step(name="Buscando la proposición") as step:
            if modo == "graphrag":
                r = await asyncio.to_thread(ficha_grafo.buscar, question, fecha)
            else:
                r = await asyncio.to_thread(listado_vec.buscar, _rag, question, fecha)
            step.output = {"uno": "Encontrada.", "varios": "Varias posibles."}.get((r or {}).get("tipo"), "")
        if r and r["tipo"] == "uno":
            await mostrar_detalle(modo, r["id"])
            return True
        if r and r["tipo"] == "varios":
            await mostrar_listado(modo, {"titulo": r["titulo"], "criterio": r.get("nota", ""),
                                         "items": r["items"]}, desde=0)
            return True
        if r and r["tipo"] == "nada":
            await cl.Message(content=r["motivo"]).send()
            return True
        # sin nada que buscar: responde el sistema del perfil

    if intencion.es_listado(question):
        async with cl.Step(name="Listando las proposiciones") as step:
            if modo == "graphrag":
                r = await asyncio.to_thread(ficha_grafo.listar, question)
            else:
                r = await asyncio.to_thread(listado_vec.listar, _rag, question)
            step.output = f"{len(r['items'])} proposiciones" if r else "Sin listado: respuesta habitual."
        # sin resultados responde el sistema del perfil: puede haber debates que lo mencionen
        if r and r["items"]:
            await mostrar_listado(modo, r, desde=0)
            return True
    return False


async def mostrar_listado(modo: str, r: dict, desde: int):
    cl.user_session.set("listado", r)
    items = r["items"]
    hasta = min(desde + listado_vec.POR_PAGINA, len(items))
    lineas = []
    if desde == 0:
        n = len(items)
        lineas.append(f"**{r['titulo']}: {n} {'proposiciones' if n != 1 else 'proposición'}**")
        if r.get("criterio"):
            lineas.append(f"*Criterio: {r['criterio']}.*")
        lineas.append("")
    for i in range(desde, hasta):
        it = items[i]
        pdf = f" · [PDF]({it['url']})" if it.get("url") else ""
        lineas.append(f"**{i + 1}.** {it['fecha']} · {it['grupo']} · {it['titulo']} · *{it['resultado']}*{pdf}")
    lineas.append("")
    que = "su ficha" if modo == "graphrag" else "el resumen de su debate"
    lineas.append(f"*Del más reciente al más antiguo. Mostrando {desde + 1}-{hasta} de {len(items)}. "
                  f"Escribe el número de una proposición (por ejemplo, {desde + 1}) para ver {que}.*")
    acciones = []
    if hasta < len(items):
        acciones.append(cl.Action(name="ver_mas", payload={"desde": hasta},
                                  label=f"Ver {min(listado_vec.POR_PAGINA, len(items) - hasta)} más"))
    elementos = []
    if desde == 0 and r.get("sparql"):
        elementos.append(cl.Text(name="Consulta SPARQL generada", display="side",
                                 content=f"```sparql\n{r['sparql']}\n```\n*{len(items)} proposiciones*"))
    contenido = "\n".join(lineas)
    if elementos:
        contenido += "\n\nConsulta SPARQL generada"
    await cl.Message(content=contenido, actions=acciones, elements=elementos).send()


@cl.action_callback("ver_mas")
async def ver_mas(action: cl.Action):
    r = cl.user_session.get("listado")
    if r:
        await mostrar_listado(cl.user_session.get("mode"), r, desde=int(action.payload.get("desde", 0)))


@cl.action_callback("abrir_ficha")
async def abrir_ficha(action: cl.Action):
    await mostrar_detalle("graphrag", action.payload["id"])


async def mostrar_detalle(modo: str, ident: str):
    if modo == "graphrag":
        async with cl.Step(name="Consultando el grafo") as step:
            f = await asyncio.to_thread(ficha_grafo.ficha, ident)
            step.output = f"{len(f['conexiones'])} conexiones"
        acciones = [cl.Action(name="abrir_ficha", payload={"id": c["id"]}, label=c["etiqueta"])
                    for c in f["conexiones"]]
        panel = cl.Text(name="Consultas SPARQL de la ficha", display="side",
                        content=f"```sparql\n{f['sparql']}\n```")
        await cl.Message(content=f["markdown"] + "\n\nConsultas SPARQL de la ficha",
                         actions=acciones, elements=[panel]).send()
    else:
        async with cl.Step(name="Leyendo el debate completo"):
            texto = await asyncio.to_thread(listado_vec.resumir, _rag, ident)
        await cl.Message(content=texto).send()
