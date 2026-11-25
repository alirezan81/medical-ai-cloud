from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from django.shortcuts import render

from .forms import DiabetesPredictionForm


DIABETES_FEATURE_NAMES = (
    'HighBP', 'HighChol', 'CholCheck', 'BMI', 'Smoker', 'Stroke',
    'HeartDiseaseorAttack', 'PhysActivity', 'Fruits', 'Veggies',
    'HvyAlcoholConsump', 'AnyHealthcare', 'NoDocbcCost', 'GenHlth',
    'MentHlth', 'PhysHlth', 'DiffWalk', 'Sex', 'Age', 'Education', 'Income',
)

DEFAULT_MODEL_ID = 'random_forest'
DIABETES_MODELS = {
    'random_forest': {
        'name': 'Random Forest',
        'path': Path(__file__).resolve().parent / 'diabetes_model.joblib',
        'metrics': (
            {'label': 'درصد پیش‌بینی درست', 'explanation': 'چه درصدی از تمام نمونه‌های آزمایشی به‌درستی پیش‌بینی شده‌اند؟', 'value': '۷۴٫۹۰٪'},
            {'label': 'درستی پیش‌بینی دیابت', 'explanation': 'از مواردی که مدل دیابت تشخیص داده، چند درصد واقعاً دارای دیابت بوده‌اند؟', 'value': '۶۵٫۰۲٪'},
            {'label': 'میزان شناسایی افراد دارای دیابت', 'explanation': 'از افرادی که واقعاً دیابت داشته‌اند، مدل چند درصد را شناسایی کرده است؟', 'value': '۸۰٫۶۳٪'},
            {'label': 'امتیاز تعادل تشخیص', 'explanation': 'این معیار میزان تعادل بین درستی پیش‌بینی دیابت و شناسایی افراد دارای دیابت را نشان می‌دهد.', 'value': '۷۱٫۹۹٪'},
        ),
        'matrix': (
            {'label': 'واقعاً بدون دیابت', 'cells': (
                {'value': '۱۷۰۶', 'description': 'تشخیص درست', 'kind': 'correct'},
                {'value': '۶۹۴', 'description': 'هشدار اشتباه', 'kind': 'incorrect'},
            )},
            {'label': 'واقعاً دارای دیابت', 'cells': (
                {'value': '۳۱۰', 'description': 'مورد شناسایی‌نشده', 'kind': 'incorrect'},
                {'value': '۱۲۹۰', 'description': 'تشخیص درست', 'kind': 'correct'},
            )},
        ),
    },
    'hist_gradient_boosting': {
        'name': 'تقویت گرادیانی',
        'path': Path(__file__).resolve().parent / 'diabetes_hist_gradient_boosting_model.joblib',
        'metrics': (
            {'label': 'درصد پیش‌بینی درست', 'explanation': 'چه درصدی از تمام نمونه‌های آزمایشی به‌درستی پیش‌بینی شده‌اند؟', 'value': '۷۴٫۷۸٪'},
            {'label': 'درستی پیش‌بینی دیابت', 'explanation': 'از مواردی که مدل دیابت تشخیص داده، چند درصد واقعاً دارای دیابت بوده‌اند؟', 'value': '۶۴٫۶۴٪'},
            {'label': 'میزان شناسایی افراد دارای دیابت', 'explanation': 'از افرادی که واقعاً دیابت داشته‌اند، مدل چند درصد را شناسایی کرده است؟', 'value': '۸۱٫۵۶٪'},
            {'label': 'امتیاز تعادل تشخیص', 'explanation': 'این معیار میزان تعادل بین درستی پیش‌بینی دیابت و شناسایی افراد دارای دیابت را نشان می‌دهد.', 'value': '۷۲٫۱۲٪'},
        ),
        'matrix': (
            {'label': 'واقعاً بدون دیابت', 'cells': (
                {'value': '۱۶۸۶', 'description': 'تشخیص درست', 'kind': 'correct'},
                {'value': '۷۱۴', 'description': 'هشدار اشتباه', 'kind': 'incorrect'},
            )},
            {'label': 'واقعاً دارای دیابت', 'cells': (
                {'value': '۲۹۵', 'description': 'مورد شناسایی‌نشده', 'kind': 'incorrect'},
                {'value': '۱۳۰۵', 'description': 'تشخیص درست', 'kind': 'correct'},
            )},
        ),
    },
    'xgboost': {
        'name': 'XGBOOST',
        'path': Path(__file__).resolve().parent / 'diabetes_xgboost_model.joblib',
        'metrics': (
            {'label': 'درصد پیش‌بینی درست', 'explanation': 'چه درصدی از تمام نمونه‌های آزمایشی به‌درستی پیش‌بینی شده‌اند؟', 'value': '۷۵٫۶۰٪'},
            {'label': 'درستی پیش‌بینی دیابت', 'explanation': 'از مواردی که مدل دیابت تشخیص داده، چند درصد واقعاً دارای دیابت بوده‌اند؟', 'value': '۶۵٫۴۸٪'},
            {'label': 'میزان شناسایی افراد دارای دیابت', 'explanation': 'از افرادی که واقعاً دیابت داشته‌اند، مدل چند درصد را شناسایی کرده است؟', 'value': '۸۲٫۵۰٪'},
            {'label': 'امتیاز تعادل تشخیص', 'explanation': 'این معیار میزان تعادل بین درستی پیش‌بینی دیابت و شناسایی افراد دارای دیابت را نشان می‌دهد.', 'value': '۷۳٫۰۱٪'},
        ),
        'matrix': (
            {'label': 'واقعاً بدون دیابت', 'cells': (
                {'value': '۱۷۰۴', 'description': 'تشخیص درست', 'kind': 'correct'},
                {'value': '۶۹۶', 'description': 'هشدار اشتباه', 'kind': 'incorrect'},
            )},
            {'label': 'واقعاً دارای دیابت', 'cells': (
                {'value': '۲۸۰', 'description': 'مورد شناسایی‌نشده', 'kind': 'incorrect'},
                {'value': '۱۳۲۰', 'description': 'تشخیص درست', 'kind': 'correct'},
            )},
        ),
    },
}

DATASET_STATISTICS = (
    {'label': 'تعداد کل نمونه‌های نهایی', 'value': '۲۰٬۰۰۰'},
    {'label': 'تعداد ردیف‌های تکراری در نمونه نهایی', 'value': '۰'},
    {'label': 'افراد بدون دیابت', 'value': '۱۲٬۰۰۰'},
    {'label': 'افراد دارای دیابت', 'value': '۸٬۰۰۰'},
    {'label': 'تعداد نمونه‌های آموزش', 'value': '۱۶٬۰۰۰'},
    {'label': 'تعداد نمونه‌های آزمون', 'value': '۴٬۰۰۰'},
)

SUBSET_STATISTICS = (
    {
        'title': 'داده‌های آموزش',
        'classes': (
            {'label': 'بدون دیابت', 'value': '۹٬۶۰۰', 'percentage': 60},
            {'label': 'دارای دیابت', 'value': '۶٬۴۰۰', 'percentage': 40},
        ),
    },
    {
        'title': 'داده‌های آزمون',
        'classes': (
            {'label': 'بدون دیابت', 'value': '۲٬۴۰۰', 'percentage': 60},
            {'label': 'دارای دیابت', 'value': '۱٬۶۰۰', 'percentage': 40},
        ),
    },
)


@lru_cache(maxsize=3)
def load_diabetes_model(model_id):
    model_config = DIABETES_MODELS.get(model_id)
    if model_config is None:
        raise ValueError('شناسه مدل معتبر نیست.')
    return joblib.load(model_config['path'])


def diabetes(request):
    result = None
    error = None
    form = DiabetesPredictionForm(request.POST if request.method == 'POST' else None)
    if request.method == 'POST':
        requested_model_id = request.POST.get('select_model') or request.POST.get(
            'selected_model', DEFAULT_MODEL_ID
        )
    else:
        requested_model_id = DEFAULT_MODEL_ID
    if requested_model_id not in DIABETES_MODELS:
        selected_model_id = DEFAULT_MODEL_ID
        error = 'الگوریتم انتخاب‌شده معتبر نیست. لطفاً یکی از گزینه‌های موجود را انتخاب کنید.'
    else:
        selected_model_id = requested_model_id

    if (
        request.method == 'POST'
        and request.POST.get('action') == 'predict'
        and error is None
        and form.is_valid()
    ):
        values = {name: form.cleaned_data[name] for name in DIABETES_FEATURE_NAMES}
        input_data = pd.DataFrame([values], columns=DIABETES_FEATURE_NAMES)
        try:
            prediction = int(load_diabetes_model(selected_model_id).predict(input_data)[0])
        except Exception:
            error = f'بارگذاری یا اجرای «{DIABETES_MODELS[selected_model_id]["name"]}» ممکن نشد. لطفاً دوباره تلاش کنید.'
        else:
            outcome = 'دارای دیابت' if prediction == 1 else 'بدون دیابت'
            result = f'بر پایه «{DIABETES_MODELS[selected_model_id]["name"]}»، نتیجه در گروه «{outcome}» قرار می‌گیرد.'

    model_reports = [
        {
            'id': model_id,
            'name': model_config['name'],
            'selected': model_id == selected_model_id,
            'metrics': model_config['metrics'],
            'matrix': model_config['matrix'],
        }
        for model_id, model_config in DIABETES_MODELS.items()
    ]
    return render(
        request,
        'prediction/diabetes.html',
        {
            'form': form,
            'result': result,
            'error': error,
            'selected_model_id': selected_model_id,
            'model_reports': model_reports,
            'dataset_statistics': DATASET_STATISTICS,
            'subset_statistics': SUBSET_STATISTICS,
        },
    )
