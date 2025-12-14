# Ce script sert à explorer les données du jeu de données Titanic.
# Il utilise les bibliothèques pandas et matplotlib pour l'analyse et la visualisation des données.
# les info sur les passagers sont les suivantes :
# 0  PassengerId  891 non-null    int64  
# 1   Survived     891 non-null    int64  
# 2   Pclass       891 non-null    int64  
# 3   Name         891 non-null    object 
# 4   Sex          891 non-null    object 
# 5   Age          714 non-null    float64
# 6   SibSp        891 non-null    int64  
# 7   Parch        891 non-null    int64  
# 8   Ticket       891 non-null    object 
# 9   Fare         891 non-null    float64
# 10  Cabin        204 non-null    object 
# 11  Embarked     889 non-null    object 

# Je veux tracer des graphiques pour visualiser la distribution des survivants en fonction des différentes caractéristiques.
import pandas as pd
import matplotlib.pyplot as plt

# Chargement des données
data = pd.read_csv('dataset/train.csv')
print(data.head()) 

# Analyse des données
print()
print("Informations sur les données :")
print(data.info())

print()
print("Statistiques descriptives :")
print(data.describe())

print()
print("Distribution des survivants :")
print(data['Survived'].value_counts())

# Visualisation des données sur une meme figure 
fig, axs = plt.subplots(2, 3, figsize=(12, 10))
# Distribution des survivants
data['Survived'].value_counts().plot(kind='bar', ax=axs[0, 0], title='Distribution des Survivants', color=['red', 'green'])
axs[0, 0].set_xticklabels(['Décédés', 'Survivants'], rotation=0)
# Distribution par classe
data['Pclass'].value_counts().sort_index().plot(kind='bar', ax=axs[0, 1], title='Distribution par Classe', color=['blue', 'orange', 'green'])
axs[0, 1].set_xticklabels(['1ère Classe', '2ème Classe', '3ème Classe'], rotation=0)
# Distribution par sexe
data['Sex'].value_counts().plot(kind='bar', ax=axs[0, 2], title='Distribution par Sexe', color=['pink', 'lightblue'])
axs[0, 2].set_xticklabels(['Femmes', 'Hommes'], rotation=0)
# Distribution par âge
data['Age'].plot(kind='hist', ax=axs[1, 0], title='Distribution par Âge', color='purple', bins=30)
axs[1, 0].set_xlabel('Âge')
# Distribution par nombre de frères/soeurs à bord
data['SibSp'].value_counts().sort_index().plot(kind='bar', ax=axs[1, 1], title='Nombre de Frères/Sœurs à Bord', color='cyan')
axs[1, 1].set_xlabel('Nombre de Frères/Sœurs')
# Distribution par tarif payé
data['Fare'].plot(kind='hist', ax=axs[1, 2], title='Distribution par Tarif Payé', color='orange', bins=30)
axs[1, 2].set_xlabel('Tarif')
plt.tight_layout()
plt.show()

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
print()
print("Données avec la nouvelle feature 'TitleRank' :")
print(data[['Name', 'TitleRank']].head())

# créer un dataset avec que les données numériques
numeric_data = data.select_dtypes(include=['float64', 'int64'])
print()
print("Données numériques :")
print(numeric_data.head())

# Visualization des correlations entre les caractéristiques avec la survie ou non
import seaborn as sns
plt.figure(figsize=(10, 6))
correlation_matrix = numeric_data.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Matrice de Corrélation des Caractéristiques')
plt.show()

# Visualization du nombre de passager y en fonction des autres données numériques en x
for column in numeric_data.columns:
    if column != 'PassengerId' and column != 'Survived':
        plt.figure(figsize=(8, 4))
        sns.histplot(data=numeric_data, x=column, hue='Survived', multiple='stack', kde=False)
        plt.title(f'Distribution de {column} par Survie')
        plt.xlabel(column)
        plt.ylabel('Nombre de Passagers')
        plt.show()