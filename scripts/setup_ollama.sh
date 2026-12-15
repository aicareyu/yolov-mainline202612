#!/usr/bin/env bash
# Install Ollama (user-local, no sudo) and pull Llama 3.2 Vision for VLM reasoning.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OLLAMA_DIR="${OLLAMA_DIR:-$ROOT/.ollama-bin}"
MODEL="${VLM_MODEL:-llama3.2-vision}"
ARCH="$(uname -m)"

case "$ARCH" in
    x86_64|amd64) OLLAMA_ASSET="ollama-linux-amd64.tar.zst" ;;
    aarch64|arm64) OLLAMA_ASSET="ollama-linux-arm64.tar.zst" ;;
    *) echo "Unsupported architecture: $ARCH"; exit 1 ;;
esac

echo "=== Mainline VLM Setup (Ollama + ${MODEL}) ==="

if command -v ollama >/dev/null 2>&1; then
    OLLAMA_BIN="ollama"
    echo "Using system Ollama: $(ollama --version 2>/dev/null || echo 'unknown')"
else
    mkdir -p "$OLLAMA_DIR"
    if [ ! -x "$OLLAMA_DIR/bin/ollama" ]; then
        echo "Downloading Ollama to $OLLAMA_DIR ..."
        TAG=$(curl -s https://api.github.com/repos/ollama/ollama/releases/latest | python3 -c "import sys,json; print(json.load(sys.stdin)['tag_name'])")
        curl -fsSL "https://github.com/ollama/ollama/releases/download/${TAG}/${OLLAMA_ASSET}" -o "/tmp/${OLLAMA_ASSET}"
        tar --use-compress-program=unzstd -C "$OLLAMA_DIR" -xf "/tmp/${OLLAMA_ASSET}"
        rm -f "/tmp/${OLLAMA_ASSET}"
    fi
    OLLAMA_BIN="$OLLAMA_DIR/bin/ollama"
    export PATH="$OLLAMA_DIR/bin:$PATH"
    echo "Ollama installed locally: $($OLLAMA_BIN --version 2>/dev/null || echo 'ok')"
fi

if ! curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
    echo "Starting Ollama server in background..."
    nohup "$OLLAMA_BIN" serve > "$ROOT/.ollama-serve.log" 2>&1 &
    sleep 4
fi

echo "Pulling ${MODEL} (may take several minutes, ~7GB)..."
"$OLLAMA_BIN" pull "${MODEL}"

echo ""
echo "=== Setup complete ==="
echo "  Model:   ${MODEL}"
echo "  API:     http://127.0.0.1:11434"
echo "  Ollama:  $OLLAMA_BIN"
echo ""
echo "Run the Flask app, detect with YOLO+ROI, then click 'VLM Reason'."
