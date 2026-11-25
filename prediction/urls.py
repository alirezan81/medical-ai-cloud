from django.urls import path

from . import views

app_name = 'prediction'

urlpatterns = [
    path('', views.diabetes, name='diabetes-home'),
    path('diabetes/', views.diabetes, name='diabetes'),
]
