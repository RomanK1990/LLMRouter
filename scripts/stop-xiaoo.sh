#!/usr/bin/env bash
# ============================================================
# Xiaoo Router - Stop Script
# ============================================================
set -euo pipefail

echo "Stopping Xiaoo Router..."
pkill -f "xiaoo_router" 2>/dev/null && echo "  Xiaoo Router stopped" || echo "  No Xiaoo Router process found"
