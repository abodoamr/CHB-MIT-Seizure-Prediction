from django.apps import AppConfig


class PredictionConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'prediction'
    
    def ready(self):
        """Load models when Django starts."""
        # Import here to avoid circular imports
        from prediction.predictor import get_predictor
        # Pre-load models (optional - can be lazy loaded on first request)
        # get_predictor()
