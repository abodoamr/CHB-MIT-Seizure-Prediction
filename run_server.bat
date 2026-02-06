@echo off
REM Run the Django development server on Windows

cd /d "%~dp0backend"

REM Set environment variables
if not defined MODELS_DIR set MODELS_DIR=..\..\experiments\chb01\checkpoints
set DJANGO_SETTINGS_MODULE=backend.settings

REM Run migrations
python manage.py migrate

REM Start server
echo Starting AuraAlert API server...
echo Models directory: %MODELS_DIR%
echo.
echo API endpoints:
echo   - POST http://localhost:8000/api/predict/
echo   - POST http://localhost:8000/api/predict/batch/
echo   - GET  http://localhost:8000/api/health/
echo   - GET  http://localhost:8000/api/status/
echo.

python manage.py runserver 0.0.0.0:8000
