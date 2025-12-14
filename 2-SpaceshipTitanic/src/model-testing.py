# Ce script sert a tester le modèle de machine learning pour prédire la survie des passagers du Spaceship Titanic.
# il utilise un fichier pickle contenant le modèle entrainé.

import pandas as pd
import pickle
import os

# Obtenir le répertoire du script pour les chemins relatifs
script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(script_dir)

# Chargement des données de test
data = pd.read_csv(os.path.join(project_dir, 'dataset/test.csv'))
print("Données de test chargées avec succès.")

# Préparation des données
data = data.drop(['Name'], axis=1)

data['Age'].fillna(data['Age'].median(), inplace=True)  # Remplissage des valeurs manquantes pour l'âge
data['HomePlanet'].fillna(data['HomePlanet'].mode()[0], inplace=True)  # Remplissage des valeurs manquantes pour HomePlanet
data['CryoSleep'].fillna(data['CryoSleep'].mode()[0], inplace=True)  # Remplissage des valeurs manquantes pour CryoSleep
data['Cabin'].fillna('Unknown', inplace=True)  # Remplissage des valeurs manquantes pour Cabin
data['Destination'].fillna(data['Destination'].mode()[0], inplace=True)  # Remplissage des valeurs manquantes pour Destination
data['VIP'].fillna(data['VIP'].mode()[0], inplace=True)  # Remplissage des valeurs manquantes pour VIP
data['RoomService'].fillna(0, inplace=True)  # Remplissage des valeurs manquantes pour RoomService
data['FoodCourt'].fillna(0, inplace=True)  # Remplissage des valeurs manquantes pour FoodCourt
data['ShoppingMall'].fillna(0, inplace=True)  # Remplissage des valeurs manquantes pour ShoppingMall
data['Spa'].fillna(0, inplace=True)  # Remplissage des valeurs manquantes pour Spa
data['VRDeck'].fillna(0, inplace=True)  # Remplissage des valeurs manquantes pour VRDeck

# Encodage des variables catégorielles
data['HomePlanet'] = data['HomePlanet'].astype('category').cat.codes
data['Destination'] = data['Destination'].astype('category').cat.codes
data['CryoSleep'] = data['CryoSleep'].map({False: 0, True: 1})
data['VIP'] = data['VIP'].map({False: 0, True: 1})
data['Cabin'] = data['Cabin'].astype('category').cat.codes

# Chargement du modèle depuis le fichier pickle
with open(os.path.join(project_dir, 'spaceship_titanic_RandomForest.pkl'), 'rb') as f:
    model = pickle.load(f)
print("Modèle chargé avec succès.")

# Prédiction sur les données de test
X_test = data.drop('Transported', axis=1)
y_pred = model.predict(X_test)

# Affichage des résultats
data['Predicted_Transported'] = y_pred
print()
print("Résultats des prédictions :")
print(data[['PassengerId', 'Predicted_Transported']].head(30))