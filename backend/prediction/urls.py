"""URL configuration for prediction API."""

from django.urls import path
from prediction import views

app_name = 'prediction'

urlpatterns = [
    # Main prediction endpoints
    path('predict/', views.predict, name='predict'),
    path('predict/batch/', views.predict_batch, name='predict_batch'),
    
    # Session management
    path('reset/', views.reset_session, name='reset_session'),
    
    # Status endpoints
    path('health/', views.health, name='health'),
    path('status/', views.status, name='status'),
]
