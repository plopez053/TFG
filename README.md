# Chatbot de las actas del Pleno del Ayuntamiento de Bilbao

Dos sistemas que responden en lenguaje natural sobre las actas del Pleno
(2007-2026) a partir de los mismos documentos, organizados en dos estructuras
de datos distintas:

- **RAG vectorial**: fragmentos de las actas en ChromaDB, recuperación híbrida
  (semántica, literal, temática y por proposición), reordenación y un LLM que
  redacta la respuesta citando las actas.
- **GraphRAG**: un grafo RDF de las proposiciones (ontología OWL, razonador
  OWL-RL) consultado con SPARQL; la consulta la monta el programa para los tipos
  de pregunta previstos o la genera un LLM, y otro LLM narra las filas.

Trabajo Fin de Grado (Escuela de Ingeniería de Bilbao, UPV/EHU). La memoria
completa está en [`memoria/latex/TFG_Memoria_Peio_Lopez_Sanchez.pdf`](memoria/latex/TFG_Memoria_Peio_Lopez_Sanchez.pdf).

| RAG vectorial | GraphRAG |
|---|---|
| ![Interfaz del RAG vectorial](memoria/latex/images/interfaz_vectorial.png) | ![Interfaz del GraphRAG](memoria/latex/images/interfaz_grafo.png) |

## Estructura

```
frontend/app.py         interfaz web (Chainlit): perfiles "RAG Vectorial" y "GraphRAG (SPARQL)"
comun/                  lo que usan los dos sistemas
  rutas.py              rutas de los datos (actas, índices, grafo)
  proveedores.py        LLM (Groq, Gemini, Ollama) y reordenación (Cohere, local)
  grupos.py             grupos políticos del Pleno
  intencion.py          detecta peticiones de listado o de una proposición concreta
vectorial/              RAG vectorial (punto de entrada: pipeline.py)
  indexado.py           de los PDF a los fragmentos en ChromaDB
  recuperacion.py       de la pregunta a los fragmentos: análisis, canales de búsqueda, reordenación y selección
  generacion.py         de los fragmentos a la respuesta: contexto, prompts, limpieza y fuentes
  pipeline.py           RAGPipeline: une las etapas; interfaz y línea de comandos
  listado.py            listados de proposiciones y resumen de una proposición
grafo/                  GraphRAG
  consulta/             respuesta a preguntas (punto de entrada: respuesta.py)
    recursos.py         el grafo RDF en memoria y los modelos de lenguaje
    pregunta.py         análisis de la pregunta, núcleo y asunto
    consulta_directa.py consulta montada por el programa, sin LLM
    plantillas.py       consulta por plantilla, sin LLM
    generacion.py       consulta generada por el LLM, con reintentos
    guardas.py          vocabulario del grafo y correcciones del SPARQL generado
    respuesta.py        graph_answer: orden de las vías, narración y fuentes
    ficha.py            ficha de una proposición y sus conexiones, sin LLM
  construccion/         construcción del grafo a partir de las actas (ver su README)
datos/                  datos generados: grafo/ (RDF, JSONL y cachés)
chroma_db/              índice vectorial de fragmentos (no se versiona; se regenera)
chroma_db_proposiciones/  índice de resúmenes de proposiciones
scripts/                descarga de las actas e índices vectoriales
evaluacion/             regresión, RAGAS y estudio SPARQL
memoria/                memoria del TFG (LaTeX y PDF) y registro de decisiones técnicas
docs/                   guía de reconstrucción (RUNBOOK.md) y decisiones de diseño posteriores
demo/                   instalación y arranque en un equipo sin LLM locales
```

## Uso

### 1. Instalación

Python 3.11–3.13 (Chainlit no admite 3.14) y [Ollama](https://ollama.com):

```
git clone https://github.com/plopez053/TFg.git && cd TFg
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull nomic-embed-text && ollama pull bge-m3      # embeddings y reordenación local
ollama pull qwen3:8b && ollama pull qwen2.5:7b          # opcionales (ver LLM_SOLO_NUBE)
```

### 2. Claves

Un fichero `.env` en la raíz del proyecto:

| Variable | Para qué |
|---|---|
| `GROQ_API_KEY` | LLM principal (`gpt-oss-120b`) |
| `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`, `GOOGLE_APPLICATION_CREDENTIALS` | Gemini en Vertex AI, respaldo de Groq y generador de SPARQL sin modelos locales |
| `COHERE_API_KEY` | reordenación; si falta o se agota, reordena `bge-m3` en local |
| `LLM_SOLO_NUBE=1` | opcional: ningún LLM en Ollama, para equipos sin GPU (Ollama sigue calculando los embeddings) |

### 3. Datos

- **Grafo**: `datos/grafo/bilbao_reasoned.ttl` viene en el repositorio; el
  GraphRAG funciona sin más.
- **Actas**: `mkdir actas && python scripts/scraper.py` descarga los PDF de la
  web del Ayuntamiento en `actas/<año>/` (sin la carpeta `actas/` en el
  proyecto, se usa la de la carpeta de al lado).
- **Índice vectorial**: `python scripts/full_rebuild.py` trocea las actas y
  calcula los embeddings en `chroma_db/` (varias horas la primera vez;
  `--year 2025` o `--actas 29-01-2026` para hacerlo por partes). El
  enriquecimiento por temas y el índice de proposiciones son pasos aparte,
  descritos en [`docs/RUNBOOK.md`](docs/RUNBOOK.md) junto con la reconstrucción
  del grafo desde cero.

### 4. Interfaz web

```
python -m chainlit run frontend/app.py --port 8000
```

En http://localhost:8000 se elige el sistema en el selector de perfil de arriba:

- **RAG Vectorial**: preguntas abiertas sobre lo que se dijo en los debates.
  Responde con una crónica por proposición y, bajo cada una, el enlace a la
  página exacta del acta en PDF.
- **GraphRAG (SPARQL)**: recuentos, rankings, evolución por años y votaciones.
  La consulta SPARQL que ha respondido se ve en el panel lateral.

Cada perfil trae preguntas de ejemplo en la pantalla de inicio. Algunas más:

| Pregunta | Mejor perfil |
|---|---|
| ¿Cuántas proposiciones sobre vivienda ha presentado cada grupo? | GraphRAG |
| ¿En qué año se rechazaron más proposiciones? | GraphRAG |
| ¿Cómo votó el PP la última proposición de Elkarrekin? | GraphRAG |
| ¿Qué ocurrió en el pleno del 26-01-2023? | Vectorial |
| ¿Qué argumentos han dado los grupos en los debates sobre vivienda social? | Vectorial |

Los dos perfiles entienden también estas peticiones:

- **Listado**: «¿qué propuestas sobre comercio ha habido?» lista todas las
  proposiciones del tema, de 25 en 25 (botón «Ver 25 más»).
- **Una proposición concreta**: su número en el listado («la 7») o
  «resumen de la propuesta sobre X del DD-MM-AAAA». El vectorial resume su
  debate (cifras, posturas, enmiendas); el GraphRAG muestra su ficha (temas,
  lugares, votación por grupo y por concejal) y otras proposiciones del mismo
  barrio o entidad.

### 5. Consola

```
python -m vectorial.pipeline --query "¿Qué se ha dicho sobre la Zona de Bajas Emisiones?"
python -m grafo.consulta.respuesta "¿Cuántas proposiciones sobre euskera se han rechazado?"
```

Para un portátil sin capacidad para LLM locales hay un instalador en
[`demo/`](demo/README.md).

## Evaluación

```
python evaluacion/regresion.py [graph|vector]     # 35 casos con resultado verificado contra las actas
python evaluacion/ragas/generar.py                # RAGAS, fase 1 (entorno principal)
.venv-ragas\Scripts\python.exe evaluacion\ragas\puntuar.py   # RAGAS, fase 2 (entorno de RAGAS)
```
