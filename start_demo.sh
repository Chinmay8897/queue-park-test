#!/usr/bin/env bash
# Queue & Parking Analytics Studio - Launch Script (POSIX/Bash)

set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
cd "$DIR"

echo "============================================================"
echo " Queue & Parking Analytics Studio - Launcher (POSIX/Bash)"
echo "============================================================"

# 1. Verify Core Repository & Models
echo -e "\n[1/3] Verifying core ML repository and frozen v3.1 models..."
python scripts/verify_colab_core.py

# 2. Start FastAPI Backend (Port 8000)
echo -e "\n[2/3] Starting FastAPI backend on http://127.0.0.1:8000..."
(cd backend && python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload) &
BACKEND_PID=$!

# 3. Start Next.js 16 Frontend (Port 3000)
echo -e "\n[3/3] Starting Next.js 16 frontend on http://localhost:3000..."
(cd frontend && npm run dev -- --port 3000) &
FRONTEND_PID=$!

cleanup() {
    echo -e "\n\nShutting down Studio servers..."
    kill $BACKEND_PID $FRONTEND_PID 2>/dev/null || true
    wait $BACKEND_PID $FRONTEND_PID 2>/dev/null || true
    echo "All servers stopped. Goodbye!"
}

trap cleanup INT TERM EXIT

echo -e "\n============================================================"
echo " Queue & Parking Analytics Studio is running!"
echo "   Frontend Studio : http://localhost:3000"
echo "   Backend REST API: http://127.0.0.1:8000"
echo "   Swagger Docs    : http://127.0.0.1:8000/docs"
echo " Press Ctrl+C to stop both servers."
echo "============================================================"

wait
