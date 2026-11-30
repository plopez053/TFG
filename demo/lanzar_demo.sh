#!/usr/bin/env bash
# Lanzador de doble clic para la demo (lo llama "Demo TFG.desktop" del Escritorio).
# Arranca Ollama si hace falta, arranca la interfaz con el entorno conda tfg,
# espera a que responda y abre el navegador. Cerrar esta ventana para la demo.
cd "$(dirname "$0")/.."

PUERTO="${PUERTO:-8000}"
URL="http://localhost:$PUERTO"
ENV_TFG="$HOME/miniconda3/envs/tfg"

# Si ya está arrancada, solo se abre el navegador
if curl -s -o /dev/null "$URL"; then
    echo "[*] La demo ya estaba arrancada. Abriendo $URL"
    xdg-open "$URL" >/dev/null 2>&1
    sleep 2
    exit 0
fi

if ! curl -s http://localhost:11434/api/tags >/dev/null; then
    echo "[*] Arrancando Ollama..."
    (ollama serve >/dev/null 2>&1 &)
    sleep 3
fi

if [ -x "$ENV_TFG/bin/python" ]; then
    export CONDA_PREFIX="$ENV_TFG"
    export PATH="$ENV_TFG/bin:$PATH"
    PY="$ENV_TFG/bin/python"
else
    PY=.venv/bin/python
fi

export LLM_SOLO_NUBE=1
echo "[*] Arrancando la interfaz con $PY ..."
"$PY" -m chainlit run frontend/app.py --port "$PUERTO" --headless &
SERVIDOR=$!

# Esperar hasta 2 minutos a que responda
for _ in $(seq 1 120); do
    if curl -s -o /dev/null "$URL"; then
        echo "[*] Lista. Abriendo $URL"
        xdg-open "$URL" >/dev/null 2>&1
        break
    fi
    if ! kill -0 "$SERVIDOR" 2>/dev/null; then
        echo "[!] La interfaz no ha arrancado. Revisa los mensajes de arriba."
        read -rp "Pulsa Intro para cerrar..."
        exit 1
    fi
    sleep 1
done

echo
echo "    Demo en marcha en $URL"
echo "    Para pararla, cierra esta ventana (o Ctrl+C)."
echo
wait "$SERVIDOR"
read -rp "La interfaz se ha parado. Pulsa Intro para cerrar..."
