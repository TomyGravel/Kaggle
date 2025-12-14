# Ce script sert à créer un modèle de machine learning pour prédire la survie des passagers du Titanic.
# Il utilise les bibliothèques pandas et scikit-learn pour le traitement des données et la modélisation.

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Chargement des données
data = pd.read_csv('dataset/train.csv')
print("Données chargées avec succès.")

data['FamilySize'] = data['SibSp'] + data['Parch'] + 1

# créeation d'une nouvelle feature 'rank' basée sur le titre dans le nom
def extract_title(name):
    if 'Mr.' in name:
        return 1
    elif 'Miss.' in name:
        return 2
    elif 'Mrs.' in name:
        return 3
    elif 'Master.' in name:
        return 4
    elif 'Rev.' in name:
        return 5
    elif 'Don.' in name:
        return 6
    else:
        return 7
data['TitleRank'] = data['Name'].apply(extract_title)

# Préparation des données
data = data.drop(['Name', 'Ticket', 'Cabin'], axis=1)  # Suppression des colonnes non pertinentes

data['Age'].fillna(data['Age'].median(), inplace=True)  # Remplissage des valeurs manquantes pour l'âge
data['Embarked'].fillna(data['Embarked'].mode()[0], inplace=True)  # Remplissage des valeurs manquantes pour l'embarquement

data = pd.get_dummies(data, columns=['Sex', 'Embarked'], drop_first=True)  # Encodage des variables catégorielles



X = data.drop('Survived', axis=1)
y = data['Survived']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Données préparées pour l'entraînement.")
# Création et entraînement du modèle
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("Modèle entraîné avec succès.")

# Évaluation du modèle
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Précision du modèle : {accuracy:.2f}")

print("Rapport de classification :")
print(classification_report(y_test, y_pred))

# Précision du modele : 0.85

# Optimization possible :
# - Hyperparameter tuning (GridSearchCV, RandomizedSearchCV)
# - Feature engineering (création de nouvelles features à partir des existantes)
# --> l'ajout de la feature 'TitleRank' en est un exemple

# autre modele avec GradientBoostingClassifier
from sklearn.ensemble import GradientBoostingClassifier
model_gb = GradientBoostingClassifier(n_estimators=1000, random_state=42)
model_gb.fit(X_train, y_train)
y_pred_gb = model_gb.predict(X_test)
accuracy_gb = accuracy_score(y_test, y_pred_gb)
print(f"Précision du modèle Gradient Boosting : {accuracy_gb:.2f}")
# Précision du modele Gradient Boosting : 0.84
# Le Gradient Boosting est une autre technique puissante pour les problèmes de classification.

# Etude des features importantes
importances = model.feature_importances_
feature_names = X.columns
feature_importances = pd.Series(importances, index=feature_names).sort_values(ascending=False)
print("Importances des features :")
print(feature_importances)
# Les features les plus importantes peuvent être utilisées pour affiner le modèle ou pour une analyse plus approfondie.
# Par exemple, on peut se concentrer sur les features les plus importantes pour créer un modèle plus simple.

# modele avec les 5 features les plus importantes
top_features = feature_importances.head(2).index
X_top = X[top_features]
X_train_top, X_test_top, y_train_top, y_test_top = train_test_split(X_top, y, test_size=0.2, random_state=42)
model_top = RandomForestClassifier(n_estimators=100, random_state=42)
model_top.fit(X_train_top, y_train_top)
y_pred_top = model_top.predict(X_test_top)
accuracy_top = accuracy_score(y_test_top, y_pred_top)
print(f"Précision du modèle avec les 5 features les plus importantes : {accuracy_top:.2f}")
# Précision du modele avec les 5 features les plus importantes : 0.79
# Ce modèle simplifié peut être utile pour des applications où la rapidité et la simplicité sont prioritaires.

# Boosted decision tree avec XGBoost
import xgboost as xgb
model_xgb = xgb.XGBClassifier(n_estimators=100, random_state=42)
model_xgb.fit(X_train, y_train)
y_pred_xgb = model_xgb.predict(X_test)
accuracy_xgb = accuracy_score(y_test, y_pred_xgb)
print(f"Précision du modèle XGBoost : {accuracy_xgb:.2f}")

# XGBoost donne un poids important aux features suivantes :
xgb_importances = model_xgb.feature_importances_
xgb_feature_importances = pd.Series(xgb_importances, index=feature_names).sort_values(ascending=False)
print("Importances des features selon XGBoost :")
print(xgb_feature_importances)

# XGBoost donne un score entre 0 et 1 à chaque feature en fonction de son importance dans la prédiction.
# Cela permet d'identifier les features les plus influentes pour le modèle.
