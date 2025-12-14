# Ce script sert à créer un modèle de machine learning pour prédire la survie des passagers du Titanic.
# Il utilise les bibliothèques pandas et scikit-learn pour le traitement des données et la modélisation.

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.decomposition import PCA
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
data = data.drop(['Name', 'Ticket','Embarked','PassengerId','Parch'], axis=1)  # Suppression des colonnes non pertinentes

# Remplissage des valeurs manquantes pour cabin
data['Cabin'].fillna('Unknown', inplace=True) # remplir les cabines manquantes par 'Unknown'
# regrouper par la première lettre de la cabine
data['CabinLetter'] = data['Cabin'].str[0] # extraire la première lettre de la cabine
data = data.drop('Cabin', axis=1)  # suppression de la colonne Cabin originale

# Affichage des différentes lettres de cabine
print(f"Lettres de cabine présentes : {data['CabinLetter'].unique()}")


data['Age'].fillna(data['Age'].median(), inplace=True)  # Remplissage des valeurs manquantes pour l'âge
# grouper par tranche d'age
data['AgeGroup'] = pd.cut(data['Age'], bins=[0, 20, 30, 50, 90], labels=False)
data = data.drop('Age', axis=1)  # suppression de la colonne Age originale
data = pd.get_dummies(data, columns=['Sex','CabinLetter'], drop_first=True)  # Encodage des variables catégorielles

# afficher le prix min et max de la fare
print(f"Prix min de la Fare : {data['Fare'].min()}")
print(f"Prix max de la Fare : {data['Fare'].max()}")
# grouper par tranche de fare
# vizualisation des quantiles de la fare
import matplotlib.pyplot as plt
import seaborn as sns
sns.histplot(data['Fare'], bins=100, kde=True)
plt.title('Distribution des prix de la Fare')
plt.xlabel('Fare')
plt.ylabel('Nombre de passagers')
plt.show()
data['FareGroup'] = pd.cut(data['Fare'], bins=[0, 25, 50, 100, 600], labels=False) # diviser en 3 quantiles
data = data.drop('Fare', axis=1)  # suppression de la colonne Fare originale
data = pd.get_dummies(data, columns=['FareGroup'], drop_first=True)  # Encodage des variables catégorielles


# applucation de PCA
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(data.drop('Survived', axis=1))
pca = PCA(n_components=9)  # garder les 10 premières composantes principales
X_pca = pca.fit_transform(X_scaled)
explained_variance = sum(pca.explained_variance_ratio_)
print(f"Variance expliquée par les 10 premières composantes principales : {explained_variance:.2f}")

X = pd.DataFrame(X_pca)
y = data['Survived']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Données préparées pour l'entraînement.")

# Création et entraînement du modèle

# Boosted decision tree avec XGBoost 
# caractéristiques: n_estimators=190, random_state=42
# signification: un BDT est un ensemble d'arbres de décision faibles combinés pour former un modèle plus robuste et précis.
# n_estimators est le nombre d'arbres dans le modèle, un nombre plus élevé peut améliorer la performance mais augmente le temps de calcul.
# random_state est utilisé pour assurer la reproductibilité des résultats en fixant la graine du générateur de nombres aléatoires.

import xgboost as xgb
model_xgb = xgb.XGBClassifier(n_estimators=190, random_state=42)
model_xgb.fit(X_train, y_train)
y_pred_xgb = model_xgb.predict(X_test)
accuracy_xgb = accuracy_score(y_test, y_pred_xgb)
print(f"Précision du modèle XGBoost : {accuracy_xgb:.2f}")

# XGBoost donne un poids important aux features suivantes :
xgb_importances = model_xgb.feature_importances_
xgb_feature_importances = pd.Series(xgb_importances, index=X_train.columns).sort_values(ascending=False)
print("Importances des features selon XGBoost :")
print(xgb_feature_importances)


# XGBoost donne un score entre 0 et 1 à chaque feature en fonction de son importance dans la prédiction.
# Cela permet d'identifier les features les plus influentes pour le modèle.
