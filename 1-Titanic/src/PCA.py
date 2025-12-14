# Ce script sert à entraîner un modèle de machine learning de random forest sur le jeu de données Titanic.
# Il utilise l'analyse en composantes principales (PCA) pour réduire la dimensionnalité des données avant de les utiliser pour l'entraînement du modèle.
# Il utilise les bibliothèques pandas et scikit-learn pour le traitement des données et la modélisation.

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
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
# l'encodage des variables catégorielles sert à transformer les variables qualitatives en variables quantitatives pour que les algorithmes de machine learning puissent les utiliser.

# nombre de features
print(f"Nombre de features avant PCA : {data.shape[1]-1}")  # -1 pour exclure la colonne cible 'Survived'

X = data.drop('Survived', axis=1)
y = data['Survived']
# Application de la PCA pour réduire la dimensionnalité
NComp = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

from sklearn.preprocessing import StandardScaler

for n_components in NComp:
    print()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X)
    explained_variance = sum(pca.explained_variance_ratio_)
    X_train, X_test, y_train, y_test = train_test_split(X_pca, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print()
    print(f"--- Précision du modèle après PCA ({n_components} composantes) : {accuracy:.2f}")




