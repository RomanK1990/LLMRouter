#!/usr/bin/env bash
# ============================================================
# Xiaoo Router - Startup Script
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
CONFIG_FILE="${PROJECT_DIR}/.configs/xiaoo_router/xiaoo_example.yaml"

set -a
source "${PROJECT_DIR}/.env"
set +a
ROUTER_LOG="/tmp/xiaoo.log"
ROUTER_PORT=8000

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

success() { echo -e "${GREEN}[OK]${NC} $*"; }
error()   { echo -e "${RED}[ERROR]${NC} $*"; }
info()    { echo -e "${YELLOW}[INFO]${NC} $*"; }

usage() {
    echo "Usage: $0 [options]"
    echo ""
    echo "Options:"
    echo "  -c, --config FILE     Config file path (default: .configs/xiaoo_router/xiaoo_example.yaml)"
    echo "  -p, --port PORT       Router port (default: 8000)"
    echo "  -r, --router NAME     LLMRouter to use (e.g., knnrouter, randomrouter)"
    echo "  --router-config FILE  Router config file path"
    echo "  --no-prefix           Don't add model name prefix"
    echo "  --list-routers        List available routers"
    echo "  -h, --help            Show this help"
    exit 0
}

ROUTER_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        -c|--config) CONFIG_FILE="$2"; shift 2 ;;
        -p|--port)   ROUTER_PORT="$2"; shift 2 ;;
        -r|--router) ROUTER_ARGS+=(--router "$2"); shift 2 ;;
        --router-config) ROUTER_ARGS+=(--router-config "$2"); shift 2 ;;
        --no-prefix) ROUTER_ARGS+=(--no-prefix); shift ;;
        --list-routers) ROUTER_ARGS+=(--list-routers); shift ;;
        -h|--help) usage ;;
        *) echo "Unknown option: $1"; usage ;;
    esac
done

pkill() {
    command pkill "$@" 2>/dev/null || true
}

# Stop existing processes
pkill -f "xiaoo_router" || true
sleep 1

echo ""
echo "============================================================"
echo "  Xiaoo Router"
echo "============================================================"

# Build command — run from project root, use uv if available
cd "$PROJECT_DIR"
if command -v uv &>/dev/null && [ -f "$PROJECT_DIR/pyproject.toml" ]; then
    ROUTER_CMD=(uv run python -m xiaoo_router --config "$CONFIG_FILE" --port "$ROUTER_PORT" "${ROUTER_ARGS[@]}")
else
    ROUTER_CMD=(python -m xiaoo_router --config "$CONFIG_FILE" --port "$ROUTER_PORT" "${ROUTER_ARGS[@]}")
fi

info "Starting Xiaoo Router..."
nohup "${ROUTER_CMD[@]}" > "$ROUTER_LOG" 2>&1 &
ROUTER_PID=$!

sleep 2

if kill -0 "$ROUTER_PID" 2>/dev/null; then
    success "Xiaoo Router started (PID: $ROUTER_PID)"
else
    error "Xiaoo Router failed to start, check log: $ROUTER_LOG"
    exit 1
fi

echo ""
echo "============================================================"
echo "  Xiaoo Router: http://localhost:$ROUTER_PORT"
echo "  API:          http://localhost:$ROUTER_PORT/v1/chat/completions"
echo "  Health:       http://localhost:$ROUTER_PORT/health"
echo "============================================================"
