import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

df = pd.read_csv('DATASET/Letterbox Movie Classification Dataset.csv')

df['Rating_Category'] = pd.cut(
    df['Average_rating'],
    bins=[0, 3.0, 3.8, 5.0],
    labels=['Low', 'Medium', 'High']
)

features = ['Runtime', 'Watches', 'List_appearances',
            'Likes', 'Fans', 'Total_ratings',
            'Lowest★', 'Medium★★★', 'Highest★★★★★']

X = df[features]
y = df['Rating_Category']

le = LabelEncoder()
y_enc = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

models = {
    'Logistic_Regression': LogisticRegression(max_iter=1000),
    'Decision_Tree': DecisionTreeClassifier(random_state=42),
    'Random_Forest': RandomForestClassifier(n_estimators=200, random_state=42),
    'KNN': KNeighborsClassifier(n_neighbors=5),
    'Gradient_Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
}

os.makedirs('ml_models', exist_ok=True)

print("Training models...\n")
for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f'{name}: {acc:.2%}\n')
    joblib.dump(model, f'ml_models/{name}.pkl')

joblib.dump(scaler, 'ml_models/scaler.pkl')
joblib.dump(le, 'ml_models/label_encoder.pkl')
print("All models saved!")