#!/bin/bash
# Run the Django development server

cd "$(dirname "$0")/backend"

# Set environment variables
export MODELS_DIR="${MODELS_DIR:-../../experiments/chb01/checkpoints}"
export DJANGO_SETTINGS_MODULE="backend.settings"

# Run migrations
python manage.py migrate

# Start server
echo "Starting AuraAlert API server..."
echo "Models directory: $MODELS_DIR"
echo "API endpoints:"
echo "  - POST http://localhost:8000/api/predict/"
echo "  - POST http://localhost:8000/api/predict/batch/"
echo "  - GET  http://localhost:8000/api/health/"
echo "  - GET  http://localhost:8000/api/status/"
echo ""

python manage.py runserver 0.0.0.0:8000
