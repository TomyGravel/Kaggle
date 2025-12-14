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


from sklearn.svm import SVC as SVMClassifier

X = data.drop('Survived', axis=1)
y = data['Survived']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Données préparées pour l'entraînement.")
# Création et entraînement du modèle
model = SVMClassifier(kernel='rbf', C=1.0, gamma='scale', random_state=42)
# C est le paramètre de régularisation, gamma définit l'influence d'un seul exemple d'entraînement
# Le noyau RBF est couramment utilisé pour les problèmes non linéaires
# Le paramètre 'scale' pour gamma est une bonne valeur par défaut
# Vous pouvez ajuster ces hyperparamètres pour améliorer les performances du modèle
# Référence : https://scikit-learn.org/stable/modules/svm.html

model.fit(X_train, y_train)
print("Modèle entraîné avec succès.")

# Évaluation du modèle
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Précision du modèle : {accuracy:.2f}")
print("Rapport de classification :")
print(classification_report(y_test, y_pred))

