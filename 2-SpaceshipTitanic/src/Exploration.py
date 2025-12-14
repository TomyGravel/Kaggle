# Ce script sert à explorer les données du jeu de données Spaceship Titanic.
# Il utilise les bibliothèques pandas et matplotlib pour l'analyse et la visualisation des données.
# les info sur les passagers sont les suivantes :
# PassengerId HomePlanet CryoSleep  Cabin  Destination   Age    VIP  RoomService  FoodCourt  ShoppingMall     Spa  VRDeck  Name  Transported

import pandas as pd
import matplotlib.pyplot as plt

# Chargement des données
data = pd.read_csv('dataset/train.csv')
print(data.head(30))

# Encodage de la colonne Transported en 0 et 1
data['Transported'] = data['Transported'].map({False: 0, True: 1})
# Encode les colonnes catégorielles en numériques
data['HomePlanet'] = data['HomePlanet'].astype('category').cat.codes

data['Destination'] = data['Destination'].astype('category').cat.codes

data['CryoSleep'] = data['CryoSleep'].map({False: 0, True: 1})
data['VIP'] = data['VIP'].map({False: 0, True: 1})
data['Cabin'] = data['Cabin'].astype('category').cat.codes

data = data.drop(['Name'], axis=1)  # Suppression des colonnes non pertinentes

# Remplissage des valeurs manquantes
data['Age'].fillna(data['Age'].median(), inplace=True)
data['RoomService'].fillna(0, inplace=True) # remplir les services manquants par 0
data['FoodCourt'].fillna(0, inplace=True) # remplir les services manquants par 0
data['ShoppingMall'].fillna(0, inplace=True) # remplir les services manquants par 0
data['Spa'].fillna(0, inplace=True) # remplir les services manquants par 0
data['VRDeck'].fillna(0, inplace=True) # remplir les services manquants par 0
# Affichage des données après encodage
print()
print("Données après encodage :")
print(data.head(30))

# Analyse des données
print()
print("Informations sur les données :")
print(data.info())



print()
print("Distribution des transportés :")
print(data['Transported'].value_counts())

# Visualisation des données sur une meme figure
fig, axs = plt.subplots(2, 3, figsize=(12, 10))
# Distribution des transportés
data['Transported'].value_counts().plot(kind='bar', ax=axs[0, 0], title='Distribution des Transportés', color=['red', 'green'])
axs[0, 0].set_xticklabels(['Non Transportés', 'Transportés'], rotation=0)
# Distribution par planète d'origine
data['HomePlanet'].value_counts().plot(kind='bar', ax=axs[0, 1], title='Distribution par Planète d\'Origine', color=['blue', 'orange', 'green'])
axs[0, 1].set_xticklabels(data['HomePlanet'].value_counts().index, rotation=0)
# Distribution par CryoSleep
data['CryoSleep'].value_counts().plot(kind='bar', ax=axs[0, 2], title='Distribution par CryoSleep', color=['pink', 'lightblue']) 
axs[0, 2].set_xticklabels(['Non en CryoSleep', 'En CryoSleep'], rotation=0)
# Distribution par âge
data['Age'].plot(kind='hist', ax=axs[1, 0], title='Distribution par Âge', color='purple', bins=30)
axs[1, 0].set_xlabel('Âge')
# Distribution par service de chambre
data['RoomService'].plot(kind='hist', ax=axs[1, 1], title='Distribution par Service de Chambre', color='cyan', bins=30)
axs[1, 1].set_xlabel('Service de Chambre')
# Distribution par tarif payé
data['FoodCourt'].plot(kind='hist', ax=axs[1, 2], title='Distribution par Food Court', color='orange', bins=30)
axs[1, 2].set_xlabel('Food Court')
plt.tight_layout()
plt.show() 



# créer un dataset avec que les données numériques
numeric_data = data.select_dtypes(include=['float64', 'int8','int16','int32','int64'])
print()
print("Données numériques :")
print(numeric_data.head())

# visualization de la matrice de correlation
import seaborn as sns
corr = numeric_data.corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm')
plt.title('Matrice de Corrélation des Caractéristiques Numériques')
plt.show()

