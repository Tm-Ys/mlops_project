#!/bin/bash
# Start MLflow UI
# Usage: bash mlflow_ui.sh

MLFLOW_URI="${1:-./mlruns}"
PORT="${2:-5000}"

echo "Starting MLflow UI..."
echo "  Tracking URI: $MLFLOW_URI"
echo "  Port: $PORT"
echo ""
echo "Open browser at: http://localhost:$PORT"
echo ""

mlflow ui --backend-store-uri "$MLFLOW_URI" --port "$PORT"
