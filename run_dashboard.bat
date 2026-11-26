@echo off
title Smart Waste Sorting System — SCADA Dashboard
color 0b

echo =======================================================================
echo   Smart Waste Sorting System — SCADA Dashboard
echo   Industrial Telemetry connected to CoppeliaSim (Port 23000)
echo =======================================================================
echo.

REM Verify Python 3.8 and core dependencies
py -3.8 -c "import streamlit, plotly, coppeliasim_zmqremoteapi_client; print('[OK] Core dependencies verified on Python 3.8')"
if errorlevel 1 (
    echo [ERROR] Installing missing dependencies...
    py -3.8 -m pip install -r requirements-dashboard.txt
)

echo.
echo [*] Launching Smart-Waste-Sorting-System Dashboard on http://localhost:8502...
echo [*] Ensure CoppeliaSim Edu is open with classifier_scene.ttt!
echo.

py -3.8 -m streamlit run dashboard.py --server.port 8502 --server.headless false

pause
