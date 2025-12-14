# Ce script sert à créer un modèle de machine learning de random forest pour prédire la survie des passagers du Titanic.
# Il utilise les bibliothèques pandas et scikit-learn pour le traitement des données et la modélisation.

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Chargement des données d'entrainement
data_train = pd.read_csv('dataset/train.csv')
# Chargement des données de test
data_test = pd.read_csv('dataset/test.csv')
print("Données chargées avec succès.")

data_train['FamilySize'] = data_train['SibSp'] + data_train['Parch'] + 1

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
data_train['TitleRank'] = data_train['Name'].apply(extract_title)

# Préparation des données
data_train = data_train.drop(['Name', 'Ticket', 'Cabin','Embarked'], axis=1)  # Suppression des colonnes non pertinentes

data_train['Age'].fillna(data_train['Age'].median(), inplace=True)  # Remplissage des valeurs manquantes pour l'âge

data_train = pd.get_dummies(data_train, columns=['Sex'], drop_first=True)  # Encodage des variables catégorielles

# Creation du modele
model = RandomForestClassifier(n_estimators=100, random_state=42)
# Entrainement du modele
model.fit(data_train.drop('Survived', axis=1), data_train['Survived'])
# sauvegarde du modele en fichier pickle
import pickle
with open('random_forest_model.pkl', 'wb') as f:
    pickle.dump(model, f)
print("Modèle entraîné et sauvegardé avec succès.")

# Préparation des données de test
data_test['FamilySize'] = data_test['SibSp'] + data_test['Parch'] + 1
data_test['TitleRank'] = data_test['Name'].apply(extract_title)
data_test = data_test.drop(['Name', 'Ticket', 'Cabin'], axis=1)
data_test['Age'].fillna(data_test['Age'].median(), inplace=True)
data_test = pd.get_dummies(data_test, columns=['Sex'], drop_first=True)

# Assurer que les colonnes de test correspondent à celles d'entrainement
missing_cols = set(data_train.columns) - set(data_test.columns) - {'Survived'}
for c in missing_cols:
    data_test[c] = 0
data_test = data_test[data_train.drop('Survived', axis=1).columns]

# Prédictions sur les données de test avec le fichier pickle
with open('random_forest_model.pkl', 'rb') as f:
    model = pickle.load(f)

predictions = model.predict(data_test)

# feature names pour l'analyse d'importance
feature_names = data_train.drop('Survived', axis=1).columns
importances = model.feature_importances_
feature_importances = pd.Series(importances, index=feature_names).sort_values(ascending=False)
print("Importances des features :")
print(feature_importances)

# Vous pouvez sauvegarder les prédictions dans un fichier CSV si nécessaire
output = pd.DataFrame({'PassengerId': data_test.index + 892, 'Survived': predictions})
output.to_csv('titanic_predictions.csv', index=False)
print("Prédictions sauvegardées dans 'titanic_predictions.csv'.")

