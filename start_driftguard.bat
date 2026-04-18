@echo off
echo ========================================
echo  DriftGuard Lite - Starting All Services
echo ========================================
echo.

cd /d "%~dp0"

echo [1/3] Starting MLflow UI...
start "MLflow UI" cmd /k "mlflow ui"
timeout /t 2 /nobreak >nul

echo [2/3] Starting FastAPI Server...
start "FastAPI" cmd /k "uvicorn api:app --reload"
timeout /t 2 /nobreak >nul

echo [3/3] Starting Dashboard...
start "Streamlit Dashboard" cmd /k "streamlit run dashboard.py"
timeout /t 2 /nobreak >nul

echo.
echo ========================================
echo  All Services Started!
echo ========================================
echo.
echo  MLflow UI:    http://localhost:5000
echo  FastAPI:      http://localhost:8000/docs
echo  Dashboard:    http://localhost:8501
echo.
echo Press any key to close this window...
pause >nul
