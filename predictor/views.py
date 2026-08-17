from django.shortcuts import render, redirect
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.models import User
from django.contrib.auth.decorators import login_required
import joblib, numpy as np, os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load_models():
    path = os.path.join(BASE, 'ml_models')
    scaler = joblib.load(f'{path}/scaler.pkl')
    le     = joblib.load(f'{path}/label_encoder.pkl')
    models = {
        'Logistic Regression': joblib.load(f'{path}/Logistic_Regression.pkl'),
        'Decision Tree':       joblib.load(f'{path}/Decision_Tree.pkl'),
        'Random Forest':       joblib.load(f'{path}/Random_Forest.pkl'),
        'KNN':                 joblib.load(f'{path}/KNN.pkl'),
        'Gradient Boosting':   joblib.load(f'{path}/Gradient_Boosting.pkl'),
    }
    return scaler, le, models

def register_view(request):
    error = ''
    if request.method == 'POST':
        u = request.POST['username']
        p = request.POST['password']
        if User.objects.filter(username=u).exists():
            error = 'Username already exists'
        else:
            User.objects.create_user(username=u, password=p)
            return redirect('login')
    return render(request, 'predictor/register.html', {'error': error})

def login_view(request):
    error = ''
    if request.method == 'POST':
        user = authenticate(request,
            username=request.POST['username'],
            password=request.POST['password'])
        if user:
            login(request, user)
            return redirect('home')
        error = 'Invalid username or password'
    return render(request, 'predictor/login.html', {'error': error})

def logout_view(request):
    logout(request)
    return redirect('login')

@login_required
def home_view(request):
    return render(request, 'predictor/home.html')

@login_required
def predict_view(request):
    if request.method != 'POST':
        return redirect('home')
    features = [
        float(request.POST.get('runtime', 0)),
        float(request.POST.get('watches', 0)),
        float(request.POST.get('list_appearances', 0)),
        float(request.POST.get('likes', 0)),
        float(request.POST.get('fans', 0)),
        float(request.POST.get('total_ratings', 0)),
        float(request.POST.get('lowest', 0)),
        float(request.POST.get('medium_ratings', 0)),
        float(request.POST.get('highest', 0)),
    ]
    scaler, le, models = load_models()
    X = scaler.transform([features])
    results = {}
    for name, model in models.items():
        pred = model.predict(X)[0]
        label = le.inverse_transform([pred])[0]
        proba = model.predict_proba(X)[0]
        conf = round(max(proba) * 100, 1)
        results[name] = {'label': label, 'confidence': conf}
    best = max(results, key=lambda k: results[k]['confidence'])
    return render(request, 'predictor/results.html', {
        'results': results,
        'best_model': best,
        'prediction': results[best]['label']
    })